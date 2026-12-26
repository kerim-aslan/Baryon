// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! The part of `core::simd` that this crate uses. A compiler without `portable_simd` gets the same names
//! over plain arrays.

#[cfg(portable_simd)]
pub(crate) use core::simd::{
	Select,
	cmp::{SimdPartialEq, SimdPartialOrd},
	f32x4, f32x8, mask32x4, mask32x8,
	num::SimdFloat,
	simd_swizzle,
};
#[cfg(portable_simd)]
pub(crate) use std::simd::StdFloat;

#[cfg(not(portable_simd))]
pub(crate) use arrays::*;

#[cfg(not(portable_simd))]
mod arrays {
	use core::ops::{Add, AddAssign, BitAnd, BitOr, Div, Index, Mul, MulAssign, Neg, Not, Sub, SubAssign};

	macro_rules! lanes {
		($float:ident, $mask:ident, $n:literal, $align:literal) => {
			#[derive(Copy, Clone, Debug, PartialEq)]
			#[repr(C, align($align))]
			pub(crate) struct $float([f32; $n]);

			/// All bits of a lane are set or clear, so that `select` is only bit operations.
			#[derive(Copy, Clone, Debug, PartialEq, Eq)]
			#[repr(C, align($align))]
			pub(crate) struct $mask([u32; $n]);

			#[allow(dead_code)]
			impl $float {
				#[inline(always)]
				pub(crate) const fn from_array(a: [f32; $n]) -> Self {
					Self(a)
				}

				#[inline(always)]
				pub(crate) const fn to_array(self) -> [f32; $n] {
					self.0
				}

				#[inline(always)]
				pub(crate) const fn as_array(&self) -> &[f32; $n] {
					&self.0
				}

				#[inline(always)]
				pub(crate) const fn splat(v: f32) -> Self {
					Self([v; $n])
				}

				#[inline(always)]
				pub(crate) fn from_slice(s: &[f32]) -> Self {
					let mut a = [0.0; $n];
					a.copy_from_slice(&s[..$n]);
					Self(a)
				}

				#[inline(always)]
				fn map(self, f: impl Fn(f32) -> f32) -> Self {
					let mut a = self.0;
					let mut i = 0;
					while i < $n {
						a[i] = f(a[i]);
						i += 1;
					}
					Self(a)
				}

				#[inline(always)]
				fn zip(self, b: Self, f: impl Fn(f32, f32) -> f32) -> Self {
					let mut a = self.0;
					let mut i = 0;
					while i < $n {
						a[i] = f(a[i], b.0[i]);
						i += 1;
					}
					Self(a)
				}

				#[inline(always)]
				fn test(self, b: Self, f: impl Fn(f32, f32) -> bool) -> $mask {
					let mut m = [0; $n];
					let mut i = 0;
					while i < $n {
						m[i] = u32::from(f(self.0[i], b.0[i])).wrapping_neg();
						i += 1;
					}
					$mask(m)
				}

				#[inline(always)]
				pub(crate) fn mul_add(self, b: Self, c: Self) -> Self {
					let mut a = self.0;
					let mut i = 0;
					while i < $n {
						a[i] = a[i].mul_add(b.0[i], c.0[i]);
						i += 1;
					}
					Self(a)
				}

				#[inline(always)]
				pub(crate) fn sqrt(self) -> Self {
					self.map(f32::sqrt)
				}

				#[inline(always)]
				pub(crate) fn abs(self) -> Self {
					self.map(f32::abs)
				}

				#[inline(always)]
				pub(crate) fn simd_min(self, b: Self) -> Self {
					self.zip(b, f32::min)
				}

				#[inline(always)]
				pub(crate) fn simd_max(self, b: Self) -> Self {
					self.zip(b, f32::max)
				}

				#[inline(always)]
				pub(crate) fn simd_lt(self, b: Self) -> $mask {
					self.test(b, |a, b| a < b)
				}

				#[inline(always)]
				pub(crate) fn simd_le(self, b: Self) -> $mask {
					self.test(b, |a, b| a <= b)
				}

				#[inline(always)]
				pub(crate) fn simd_gt(self, b: Self) -> $mask {
					self.test(b, |a, b| a > b)
				}

				#[inline(always)]
				pub(crate) fn simd_ge(self, b: Self) -> $mask {
					self.test(b, |a, b| a >= b)
				}

				#[inline(always)]
				pub(crate) fn simd_ne(self, b: Self) -> $mask {
					self.test(b, |a, b| a != b)
				}
			}

			#[allow(dead_code)]
			impl $mask {
				#[inline(always)]
				pub(crate) const fn splat(v: bool) -> Self {
					Self([(v as u32).wrapping_neg(); $n])
				}

				#[inline(always)]
				pub(crate) fn from_array(b: [bool; $n]) -> Self {
					Self(b.map(|b| u32::from(b).wrapping_neg()))
				}

				#[inline(always)]
				pub(crate) fn to_array(self) -> [bool; $n] {
					self.0.map(|m| m != 0)
				}

				#[inline(always)]
				pub(crate) fn to_bitmask(self) -> u64 {
					let mut bits = 0;
					let mut i = 0;
					while i < $n {
						bits |= (self.0[i] & 1) << i;
						i += 1;
					}
					u64::from(bits)
				}

				#[inline(always)]
				pub(crate) fn any(self) -> bool {
					self.to_bitmask() != 0
				}

				#[inline(always)]
				pub(crate) fn all(self) -> bool {
					self.to_bitmask() == (1 << $n) - 1
				}

				#[inline(always)]
				pub(crate) fn select(self, a: $float, b: $float) -> $float {
					let mut r = b.0;
					let mut i = 0;
					while i < $n {
						let m = self.0[i];
						r[i] = f32::from_bits((a.0[i].to_bits() & m) | (b.0[i].to_bits() & !m));
						i += 1;
					}
					$float(r)
				}

				#[inline(always)]
				fn zip(self, b: Self, f: impl Fn(u32, u32) -> u32) -> Self {
					let mut a = self.0;
					let mut i = 0;
					while i < $n {
						a[i] = f(a[i], b.0[i]);
						i += 1;
					}
					Self(a)
				}
			}

			lanes!(@op $float, Add, add, AddAssign, add_assign);
			lanes!(@op $float, Sub, sub, SubAssign, sub_assign);
			lanes!(@op $float, Mul, mul, MulAssign, mul_assign);

			impl Div for $float {
				type Output = Self;
				#[inline(always)]
				fn div(self, b: Self) -> Self {
					self.zip(b, |a, b| a / b)
				}
			}

			impl Neg for $float {
				type Output = Self;
				#[inline(always)]
				fn neg(self) -> Self {
					self.map(|a| -a)
				}
			}

			impl Index<usize> for $float {
				type Output = f32;
				#[inline(always)]
				fn index(&self, i: usize) -> &f32 {
					&self.0[i]
				}
			}

			impl BitAnd for $mask {
				type Output = Self;
				#[inline(always)]
				fn bitand(self, b: Self) -> Self {
					self.zip(b, |a, b| a & b)
				}
			}

			impl BitOr for $mask {
				type Output = Self;
				#[inline(always)]
				fn bitor(self, b: Self) -> Self {
					self.zip(b, |a, b| a | b)
				}
			}

			impl Not for $mask {
				type Output = Self;
				#[inline(always)]
				fn not(self) -> Self {
					self.zip(self, |a, _| !a)
				}
			}
		};
		(@op $float:ident, $op:ident, $f:ident, $assign:ident, $g:ident) => {
			impl $op for $float {
				type Output = Self;
				#[inline(always)]
				fn $f(self, b: Self) -> Self {
					self.zip(b, |a, b| a.$f(b))
				}
			}

			impl $assign for $float {
				#[inline(always)]
				fn $g(&mut self, b: Self) {
					*self = (*self).$f(b);
				}
			}
		};
	}

	lanes!(f32x4, mask32x4, 4, 16);
	lanes!(f32x8, mask32x8, 8, 32);

	/// The result has as many lanes as there are indices: 4 or 8.
	macro_rules! simd_swizzle {
		($a:expr, [$i0:expr, $i1:expr, $i2:expr, $i3:expr]) => {
			simd_swizzle!($a, $a, [$i0, $i1, $i2, $i3])
		};
		($a:expr, $b:expr, [$($i:literal),+]) => {{
			let (a, b) = ($a.to_array(), $b.to_array());
			let n = a.len();
			simd_swizzle!(@from [$(if $i < n { a[$i % n] } else { b[$i % n] }),+])
		}};
		(@from [$a:expr, $b:expr, $c:expr, $d:expr]) => {
			$crate::lanes::f32x4::from_array([$a, $b, $c, $d])
		};
		(@from [$($v:expr),+]) => {
			$crate::lanes::f32x8::from_array([$($v),+])
		};
	}
	pub(crate) use simd_swizzle;
}
