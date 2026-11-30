// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
	let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
	let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

	// On x86_64-pc-windows-gnu, nimbus_math references C23 f128 trig symbols
	// (tanf128, acosf128, asinf128, atan2f128) which MinGW UCRT exposes as
	// quadmath *q symbols. Provide a forwarding archive at link time.
	if target_os == "windows" && target_env == "gnu" {
		let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
		let c_path = out_dir.join("f128_shim.c");
		let obj_path = out_dir.join("f128_shim.o");

		let shim_src = r#"
#include <quadmath.h>

__float128 sinf128(__float128 x) { return sinq(x); }
__float128 cosf128(__float128 x) { return cosq(x); }
__float128 tanf128(__float128 x) { return tanq(x); }
__float128 acosf128(__float128 x) { return acosq(x); }
__float128 asinf128(__float128 x) { return asinq(x); }
__float128 atan2f128(__float128 y, __float128 x) { return atan2q(y, x); }
"#;
		fs::write(&c_path, shim_src).expect("failed to write f128_shim.c");

		let status_cc = Command::new("x86_64-w64-mingw32-gcc")
			.args(["-O2", "-c"])
			.arg(&c_path)
			.arg("-o")
			.arg(&obj_path)
			.status()
			.expect("failed to invoke x86_64-w64-mingw32-gcc");
		assert!(status_cc.success(), "f128_shim.c compilation failed");

		println!("cargo:rustc-link-arg={}", obj_path.display());
		println!("cargo:rustc-link-arg=-lquadmath");
	}
}
