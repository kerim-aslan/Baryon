// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

pub(crate) const COLORING_THRESHOLD: usize = 128;
#[cfg(feature = "parallel")]
pub(super) const MIN_RAYON_BUCKET_SIZE: usize = 128;
#[cfg(feature = "parallel")]
pub(super) const MIN_RAYON_CHUNK_SIZE: usize = 32;

#[derive(Debug, Clone, Default)]
pub(crate) struct ColorBuckets {
	pub(crate) order: Vec<usize>,
	pub(crate) ranges: Vec<(usize, usize)>,
	#[cfg(feature = "parallel")]
	pub(crate) max_bucket_len: usize,
}

impl ColorBuckets {
	pub(crate) fn clear(&mut self) {
		self.order.clear();
		self.ranges.clear();
		#[cfg(feature = "parallel")]
		{
			self.max_bucket_len = 0;
		}
	}
}

/// Reusable scratch buffers for deterministic graph coloring and permutation.
#[derive(Debug, Default)]
pub(crate) struct ColoringScratch {
	body_masks: Vec<u64>,
	overflow_colors: Vec<Vec<u32>>,
	overflow_used: bool,
	stamp: Vec<u32>,
	epoch: u32,
	assigned: Vec<(usize, usize)>,
	color_counts: Vec<usize>,
	write_pos: Vec<usize>,
	pub(crate) perm_dest: Vec<usize>,
}

/// Deterministic greedy graph coloring over dynamic body endpoints, reusing scratch buffers.
pub(crate) fn color_constraints_into(
	num_bodies: usize,
	is_dynamic: impl Fn(usize) -> bool,
	pairs: impl Iterator<Item = (usize, (usize, usize))>,
	expected_len: usize,
	scratch: &mut ColoringScratch,
	out: &mut ColorBuckets,
) {
	out.clear();
	if expected_len == 0 {
		return;
	}

	scratch.body_masks.clear();
	scratch.body_masks.resize(num_bodies, 0);
	if scratch.overflow_used {
		for v in &mut scratch.overflow_colors {
			v.clear();
		}
		scratch.overflow_used = false;
	}
	scratch.assigned.clear();
	scratch.assigned.reserve(expected_len);
	scratch.color_counts.clear();

	for (orig_idx, (ia, ib)) in pairs {
		let dyn_a = is_dynamic(ia);
		let dyn_b = is_dynamic(ib);

		let used_mask =
			(if dyn_a { scratch.body_masks[ia] } else { 0 }) | (if dyn_b { scratch.body_masks[ib] } else { 0 });

		let color = if used_mask != u64::MAX {
			let c = used_mask.trailing_ones() as usize;
			let bit = 1u64 << c;
			if dyn_a {
				scratch.body_masks[ia] |= bit;
			}
			if dyn_b {
				scratch.body_masks[ib] |= bit;
			}
			c
		} else {
			if !scratch.overflow_used {
				if scratch.overflow_colors.len() < num_bodies {
					scratch.overflow_colors.resize_with(num_bodies, Vec::new);
				}
				scratch.overflow_used = true;
			}
			scratch.epoch = scratch.epoch.wrapping_add(1);
			if scratch.epoch == 0 {
				scratch.stamp.fill(0);
				scratch.epoch = 1;
			}
			let epoch = scratch.epoch;
			if dyn_a {
				for &c in &scratch.overflow_colors[ia] {
					let off = (c as usize) - 64;
					if off >= scratch.stamp.len() {
						scratch.stamp.resize(off + 1, 0);
					}
					scratch.stamp[off] = epoch;
				}
			}
			if dyn_b {
				for &c in &scratch.overflow_colors[ib] {
					let off = (c as usize) - 64;
					if off >= scratch.stamp.len() {
						scratch.stamp.resize(off + 1, 0);
					}
					scratch.stamp[off] = epoch;
				}
			}
			let mut off = 0usize;
			while off < scratch.stamp.len() && scratch.stamp[off] == epoch {
				off += 1;
			}
			let c = 64 + off;
			let c_u32 = c as u32;
			if dyn_a {
				scratch.overflow_colors[ia].push(c_u32);
			}
			if dyn_b {
				scratch.overflow_colors[ib].push(c_u32);
			}
			c
		};

		if color >= scratch.color_counts.len() {
			scratch.color_counts.resize(color + 1, 0);
		}
		scratch.color_counts[color] += 1;
		scratch.assigned.push((orig_idx, color));
	}

	let n = scratch.assigned.len();
	if n == 0 {
		return;
	}

	let num_colors = scratch.color_counts.len();
	out.ranges.reserve(num_colors);
	scratch.write_pos.clear();
	scratch.write_pos.reserve(num_colors);
	#[cfg(feature = "parallel")]
	let mut max_bucket_len = 0usize;
	let mut offset = 0usize;
	for &count in &scratch.color_counts {
		out.ranges.push((offset, offset + count));
		scratch.write_pos.push(offset);
		#[cfg(feature = "parallel")]
		if count > max_bucket_len {
			max_bucket_len = count;
		}
		offset += count;
	}

	out.order.resize(n, 0);
	for &(orig_idx, color) in &scratch.assigned {
		let pos = scratch.write_pos[color];
		out.order[pos] = orig_idx;
		scratch.write_pos[color] = pos + 1;
	}
	#[cfg(feature = "parallel")]
	{
		out.max_bucket_len = max_bucket_len;
	}
}

/// Deterministic greedy graph coloring over dynamic body endpoints.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn color_constraints(
	num_bodies: usize,
	is_dynamic: impl Fn(usize) -> bool,
	pairs: impl Iterator<Item = (usize, (usize, usize))>,
	expected_len: usize,
) -> ColorBuckets {
	let mut scratch = ColoringScratch::default();
	let mut out = ColorBuckets::default();
	color_constraints_into(num_bodies, is_dynamic, pairs, expected_len, &mut scratch, &mut out);
	out
}

/// Applies a permutation `perm` in-place to two parallel slices `a` and `b`.
pub(super) fn apply_permutation_in_place<A, B>(a: &mut [A], b: &mut [B], perm: &[usize], dest: &mut Vec<usize>) {
	let n = perm.len();
	debug_assert_eq!(a.len(), n);
	debug_assert_eq!(b.len(), n);
	if n <= 1 {
		return;
	}

	dest.clear();
	dest.resize(n, 0);
	for (final_pos, &orig_pos) in perm.iter().enumerate() {
		dest[orig_pos] = final_pos;
	}

	for i in 0..n {
		while dest[i] != i {
			let target = dest[i];
			a.swap(i, target);
			b.swap(i, target);
			dest.swap(i, target);
		}
	}
}

#[cfg(test)]
mod tests {
	use super::color_constraints;

	#[test]
	fn static_floor_clique_exclusion_and_overflow_coloring() {
		let num_bodies = 401;
		let is_dyn = |idx: usize| idx != 0;
		let mut pairs = Vec::new();
		for i in 1..=400 {
			pairs.push((pairs.len(), (i, 0)));
		}
		for r in 0..20 {
			for c in 0..20 {
				let idx = 1 + r * 20 + c;
				if c + 1 < 20 {
					pairs.push((pairs.len(), (idx, idx + 1)));
				}
				if r + 1 < 20 {
					pairs.push((pairs.len(), (idx, idx + 20)));
				}
			}
		}
		let buckets = color_constraints(num_bodies, is_dyn, pairs.iter().copied(), pairs.len());
		assert!(
			buckets.ranges.len() <= 16,
			"expected <= 16 colors, got {}",
			buckets.ranges.len()
		);

		for &(start, end) in &buckets.ranges {
			let mut seen = vec![false; num_bodies];
			for &orig_idx in &buckets.order[start..end] {
				let (_, (ia, ib)) = pairs[orig_idx];
				if is_dyn(ia) {
					assert!(!seen[ia], "duplicate dynamic body {ia} in color");
					seen[ia] = true;
				}
				if is_dyn(ib) {
					assert!(!seen[ib], "duplicate dynamic body {ib} in color");
					seen[ib] = true;
				}
			}
		}

		let star_n = 81;
		let star_pairs: Vec<(usize, (usize, usize))> = (1..=80).map(|leaf| (leaf - 1, (0, leaf))).collect();
		let star_buckets = color_constraints(star_n, |_| true, star_pairs.iter().copied(), star_pairs.len());
		assert_eq!(star_buckets.ranges.len(), 80);
		for &(start, end) in &star_buckets.ranges {
			assert_eq!(end - start, 1);
		}
	}
}
