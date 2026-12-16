// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

#![allow(missing_docs)]

use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const COPYRIGHT_LINE: &str = "// Copyright (C) 2025-2026 Kerim Aslan";
const LICENSE_LINE: &str = "// SPDX-License-Identifier: GPL-3.0-only";

fn main() -> ExitCode {
	let mut args = env::args().skip(1);
	let Some(cmd) = args.next() else {
		print_usage();
		return ExitCode::SUCCESS;
	};

	let res = match cmd.as_str() {
		"clippy" => run_clippy(),
		"clippy-new" => run_clippy_new(),
		"license" => run_license(),
		"test" => run_test(),
		"fmt" => run_fmt(),
		"doc" => run_doc(),
		"bench" => run_bench(),
		"perf" => {
			let rest: Vec<String> = args.collect();
			run_perf(&rest)
		}
		"pgo" => {
			let rest: Vec<String> = args.collect();
			run_pgo(&rest)
		}
		"observer" => run_observer(),
		"ci" => run_ci(),
		"help" | "--help" | "-h" => {
			print_usage();
			Ok(())
		}
		other => {
			eprintln!("Unknown xtask subcommand: {other}");
			print_usage();
			Err(())
		}
	};

	if res.is_ok() {
		ExitCode::SUCCESS
	} else {
		ExitCode::FAILURE
	}
}

fn print_usage() {
	println!(
		"Baryon xtask CI runner\n\
         \n\
         USAGE:\n\
         \tcargo xtask <SUBCOMMAND>\n\
         \n\
         SUBCOMMANDS:\n\
         \tci          Run license, fmt, clippy, test, doc (crates/*), bench, and observer\n\
         \tlicense     Verify SPDX GPL-3.0-only headers on all new Rust sources\n\
         \tfmt         Run cargo fmt --all -- --check\n\
         \tclippy      Run cargo clippy --workspace --all-targets -- -D warnings\n\
         \tclippy-new  Run cargo clippy on baryon, crates/*, and xtask with -D warnings\n\
         \ttest        Run cargo test --workspace\n\
         \tdoc         Build docs for baryon and crates/* with RUSTDOCFLAGS=-D warnings\n\
         \tbench       Compile all Criterion micro-benchmarks (cargo bench --no-run)\n\
         \tperf        Run phase-breakdown performance matrix (pass --help after -- for options)\n\
         \tpgo         Build release workspace using 3-step Profile-Guided Optimization\n\
         \tobserver    Lint and test observer/ if present\n\
         \thelp        Show this message"
	);
}

fn workspace_root() -> PathBuf {
	let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
	manifest_dir.parent().map(Path::to_path_buf).unwrap_or(manifest_dir)
}

fn cargo_cmd(args: &[&str], extra_env: &[(&str, &str)], cwd: Option<&Path>) -> Result<(), ()> {
	let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
	let mut cmd = Command::new(cargo);
	cmd.args(args);
	if let Some(dir) = cwd {
		cmd.current_dir(dir);
	}
	for &(k, v) in extra_env {
		if k == "CARGO_ENCODED_RUSTFLAGS" {
			cmd.env_remove("RUSTFLAGS");
		}
		cmd.env(k, v);
	}
	let status = cmd.status().map_err(|e| {
		eprintln!("Failed to execute cargo {args:?}: {e}");
	})?;
	if !status.success() {
		eprintln!("Command failed ({status}): cargo {}", args.join(" "));
		return Err(());
	}
	Ok(())
}

fn discover_crates(root: &Path) -> io::Result<Vec<String>> {
	let crates_dir = root.join("crates");
	let mut names = Vec::new();
	if !crates_dir.is_dir() {
		return Ok(names);
	}
	for entry in fs::read_dir(&crates_dir)? {
		let entry = entry?;
		let path = entry.path();
		if path.is_dir()
			&& path.join("Cargo.toml").is_file()
			&& let Some(name) = path.file_name().and_then(|s| s.to_str())
		{
			names.push(name.to_owned());
		}
	}
	names.sort();
	Ok(names)
}

fn run_fmt() -> Result<(), ()> {
	cargo_cmd(&["fmt", "--all", "--", "--check"], &[], None)
}

fn run_clippy() -> Result<(), ()> {
	cargo_cmd(
		&["clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
		&[],
		None,
	)?;
	cargo_cmd(
		&[
			"clippy",
			"--workspace",
			"--all-targets",
			"--all-features",
			"--",
			"-D",
			"warnings",
		],
		&[],
		None,
	)
}

fn run_clippy_new() -> Result<(), ()> {
	let root = workspace_root();
	let crates = discover_crates(&root).map_err(|e| {
		eprintln!("Failed to discover crates: {e}");
	})?;
	let mut args: Vec<String> = vec!["clippy".to_owned()];
	for name in &crates {
		args.push("-p".to_owned());
		args.push(name.clone());
	}
	args.push("-p".to_owned());
	args.push("baryon".to_owned());
	args.push("-p".to_owned());
	args.push("xtask".to_owned());
	args.extend([
		"--all-targets".to_owned(),
		"--all-features".to_owned(),
		"--".to_owned(),
		"-D".to_owned(),
		"warnings".to_owned(),
	]);
	let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
	cargo_cmd(&arg_refs, &[], Some(&root))
}

fn run_test() -> Result<(), ()> {
	cargo_cmd(&["test", "--workspace"], &[], None)?;
	cargo_cmd(&["test", "--workspace", "--all-features"], &[], None)
}

fn run_doc() -> Result<(), ()> {
	let root = workspace_root();
	let crates = discover_crates(&root).map_err(|e| {
		eprintln!("Failed to discover crates: {e}");
	})?;
	if crates.is_empty() {
		println!("No crates under crates/ to document.");
		return Ok(());
	}
	let mut args: Vec<String> = vec!["doc".to_owned(), "-p".to_owned(), "baryon".to_owned()];
	for name in &crates {
		args.push("-p".to_owned());
		args.push(name.clone());
	}
	args.push("--no-deps".to_owned());
	args.push("--all-features".to_owned());
	let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
	cargo_cmd(&arg_refs, &[("RUSTDOCFLAGS", "-D warnings")], Some(&root))
}

fn run_bench() -> Result<(), ()> {
	cargo_cmd(&["bench", "--workspace", "--no-run"], &[], None)
}

fn run_perf(extra_args: &[String]) -> Result<(), ()> {
	let mut args: Vec<&str> = vec!["bench", "--bench", "perf_matrix", "--"];
	let forwarded = if extra_args.first().map(String::as_str) == Some("--") {
		&extra_args[1..]
	} else {
		extra_args
	};
	for arg in forwarded {
		args.push(arg.as_str());
	}
	cargo_cmd(&args, &[], None)
}

const BASE_PGO_ARGS: &[&str] = &[
	"-C",
	"target-feature=+sse4.1,+sse4.2,+avx,+avx2,+bmi1,+bmi2,+popcnt,+lzcnt,-fma",
	"-Z",
	"tune-cpu=native",
	"-Z",
	"location-detail=none",
];

fn find_llvm_profdata() -> Option<PathBuf> {
	let exe = if cfg!(windows) {
		"llvm-profdata.exe"
	} else {
		"llvm-profdata"
	};
	if Command::new(exe).arg("--version").output().is_ok_and(|o| o.status.success()) {
		return Some(PathBuf::from(exe));
	}
	let rustc = env::var("RUSTC").unwrap_or_else(|_| "rustc".to_owned());
	let sysroot_out = Command::new(&rustc).args(["--print", "sysroot"]).output().ok()?;
	if !sysroot_out.status.success() {
		return None;
	}
	let sysroot = PathBuf::from(String::from_utf8_lossy(&sysroot_out.stdout).trim());
	let host_out = Command::new(&rustc).arg("-vV").output().ok()?;
	let host_str = String::from_utf8_lossy(&host_out.stdout);
	let host = host_str
		.lines()
		.find_map(|l| l.strip_prefix("host:"))
		.map(str::trim)?;
	let candidate = sysroot.join("lib").join("rustlib").join(host).join("bin").join(exe);
	candidate.is_file().then_some(candidate)
}

fn run_pgo(extra_args: &[String]) -> Result<(), ()> {
	let forwarded = if extra_args.first().map(String::as_str) == Some("--") {
		&extra_args[1..]
	} else {
		extra_args
	};
	if forwarded.iter().any(|a| a == "--help" || a == "-h") {
		println!(
			"Usage: cargo xtask pgo [-- <perf_matrix args...>]\n\
             Runs the 3-step PGO pipeline:\n\
             \t1. Instrument and run perf_matrix (-Cprofile-generate)\n\
             \t2. Merge profiles with llvm-profdata merge\n\
             \t3. Build release workspace (-Cprofile-use)"
		);
		return Ok(());
	}

	let root = workspace_root();
	let pgo_dir = root.join("target").join("pgo-data");
	if pgo_dir.exists() {
		fs::remove_dir_all(&pgo_dir).map_err(|e| {
			eprintln!("Failed to clean {}: {e}", pgo_dir.display());
		})?;
	}
	fs::create_dir_all(&pgo_dir).map_err(|e| {
		eprintln!("Failed to create {}: {e}", pgo_dir.display());
	})?;

	let profdata = find_llvm_profdata().ok_or_else(|| {
		eprintln!("Could not locate llvm-profdata in PATH or rustc sysroot (try `rustup component add llvm-tools-preview`).");
	})?;

	let pgo_dir_str = pgo_dir.to_string_lossy().into_owned();
	let mut gen_args: Vec<String> = BASE_PGO_ARGS.iter().map(|s| (*s).to_owned()).collect();
	gen_args.push(format!("-Cprofile-generate={pgo_dir_str}"));
	let gen_flags = gen_args.join("\x1f");
	println!("==> Step 1/3: Generating PGO profiles in {pgo_dir_str}");
	let mut train_args: Vec<&str> = vec!["bench", "--bench", "perf_matrix", "--"];
	if forwarded.is_empty() {
		train_args.extend(["--scene", "all", "--sizes", "250,1000", "--threads", "1,4"]);
	} else {
		for arg in forwarded {
			train_args.push(arg.as_str());
		}
	}
	cargo_cmd(&train_args, &[("CARGO_ENCODED_RUSTFLAGS", &gen_flags)], Some(&root))?;

	let merged = pgo_dir.join("merged.profdata");
	let merged_str = merged.to_string_lossy().into_owned();
	println!("==> Step 2/3: Merging PGO profiles -> {merged_str}");
	let merge_status = Command::new(&profdata)
		.args(["merge", "-o", &merged_str, &pgo_dir_str])
		.current_dir(&root)
		.status()
		.map_err(|e| {
			eprintln!("Failed to execute {}: {e}", profdata.display());
		})?;
	if !merge_status.success() {
		eprintln!("llvm-profdata merge failed ({merge_status})");
		return Err(());
	}

	let mut use_args: Vec<String> = BASE_PGO_ARGS.iter().map(|s| (*s).to_owned()).collect();
	use_args.push(format!("-Cprofile-use={merged_str}"));
	let use_flags = use_args.join("\x1f");
	println!("==> Step 3/3: Building release workspace with PGO profile");
	cargo_cmd(
		&["build", "--release", "--workspace"],
		&[("CARGO_ENCODED_RUSTFLAGS", &use_flags)],
		Some(&root),
	)
}

fn run_observer() -> Result<(), ()> {
	let root = workspace_root();
	let obs_dir = root.join("observer");
	let manifest = obs_dir.join("Cargo.toml");
	if !manifest.is_file() {
		println!("Note: observer/ is not yet created; skipping observer check.");
		return Ok(());
	}
	let manifest_str = manifest.to_string_lossy().into_owned();
	cargo_cmd(
		&["fmt", "--manifest-path", &manifest_str, "--", "--check"],
		&[],
		Some(&root),
	)?;
	cargo_cmd(
		&[
			"clippy",
			"--manifest-path",
			&manifest_str,
			"--all-targets",
			"--",
			"-D",
			"warnings",
		],
		&[],
		Some(&root),
	)?;
	cargo_cmd(&["test", "--manifest-path", &manifest_str], &[], Some(&root))
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
	if !dir.is_dir() {
		return Ok(());
	}
	for entry in fs::read_dir(dir)? {
		let entry = entry?;
		let path = entry.path();
		if path.is_dir() {
			let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
			if name == "target" || name == "Nimbus" || name.starts_with('.') {
				continue;
			}
			collect_rs_files(&path, out)?;
		} else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
			out.push(path);
		}
	}
	Ok(())
}

fn run_license() -> Result<(), ()> {
	let root = workspace_root();
	let scan_dirs = ["crates", "xtask", "src", "examples", "benches", "tests", "observer"];
	let mut files = Vec::new();
	for dir in scan_dirs {
		let path = root.join(dir);
		collect_rs_files(&path, &mut files).map_err(|e| {
			eprintln!("Error scanning {}: {e}", path.display());
		})?;
	}
	files.sort();

	let mut invalid = Vec::new();
	for file in &files {
		let content = fs::read_to_string(file).map_err(|e| {
			eprintln!("Failed to read {}: {e}", file.display());
		})?;
		let mut lines = content.lines();
		let line1 = lines.next().unwrap_or("");
		let line2 = lines.next().unwrap_or("");
		if line1 != COPYRIGHT_LINE || line2 != LICENSE_LINE {
			invalid.push(file.clone());
		}
	}

	if invalid.is_empty() {
		println!("License check passed ({} files checked).", files.len());
		Ok(())
	} else {
		eprintln!(
			"License check failed ({} file(s) missing SPDX GPL-3.0-only header):",
			invalid.len()
		);
		for file in invalid {
			eprintln!("  - {}", file.display());
		}
		Err(())
	}
}

fn run_ci() -> Result<(), ()> {
	run_license()?;
	run_fmt()?;
	run_clippy()?;
	run_test()?;
	run_doc()?;
	run_bench()?;
	run_observer()?;
	Ok(())
}
