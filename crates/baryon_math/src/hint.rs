// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Branch hints with stable Rust, the same way `core::hint::{likely, unlikely}` do it.

use core::hint::cold_path;

/// Tells the compiler that `b` is usually `true`.
#[inline(always)]
#[must_use]
pub const fn likely(b: bool) -> bool {
	if b {
		true
	} else {
		cold_path();
		false
	}
}

/// Tells the compiler that `b` is usually `false`.
#[inline(always)]
#[must_use]
pub const fn unlikely(b: bool) -> bool {
	if b {
		cold_path();
		true
	} else {
		false
	}
}
