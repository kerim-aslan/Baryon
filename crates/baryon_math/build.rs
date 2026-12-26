// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Asks the compiler whether it has `core::simd` (`portable_simd`). Without it `lanes.rs` uses plain arrays.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::{env, fs};

const PROBE: &str = "
use core::simd::cmp::{SimdPartialEq, SimdPartialOrd};
use core::simd::num::SimdFloat;
use core::simd::{Select, f32x4, f32x8, mask32x4, mask32x8, simd_swizzle};
use std::simd::StdFloat;
pub fn four(a: f32x4, b: f32x4) -> f32x4 {
	let m: mask32x4 = a.simd_lt(b) & a.simd_ne(b);
	m.select(simd_swizzle!(a, b, [0, 4, 1, 5]).simd_min(b), a.mul_add(b, a).sqrt())
}
pub fn eight(a: f32x8, b: f32x8) -> u64 {
	let m: mask32x8 = a.simd_ge(b);
	m.to_bitmask()
}
";

fn compiles(name: &str, source: &str) -> bool {
	let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
	let file = out.join(format!("{name}.rs"));
	if fs::write(&file, source).is_err() {
		return false;
	}
	Command::new(env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
		.args(["--edition=2024", "--crate-type=lib", "--emit=metadata", "--crate-name", name, "--target"])
		.arg(env::var_os("TARGET").expect("TARGET"))
		.arg("-o")
		.arg(out.join(format!("{name}.rmeta")))
		.arg(&file)
		.stdout(Stdio::null())
		.stderr(Stdio::null())
		.status()
		.is_ok_and(|status| status.success())
}

fn main() {
	println!("cargo::rerun-if-changed=build.rs");
	println!("cargo::rerun-if-env-changed=BARYON_NO_PORTABLE_SIMD");
	println!("cargo::rustc-check-cfg=cfg(portable_simd, portable_simd_gate)");
	if env::var_os("BARYON_NO_PORTABLE_SIMD").is_some() {
		return;
	}
	if compiles("probe_stable", PROBE) {
		println!("cargo::rustc-cfg=portable_simd");
	} else if compiles("probe_gated", &format!("#![feature(portable_simd)]\n{PROBE}")) {
		println!("cargo::rustc-cfg=portable_simd");
		println!("cargo::rustc-cfg=portable_simd_gate");
	}
}
