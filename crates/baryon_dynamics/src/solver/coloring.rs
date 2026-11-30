// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

pub(crate) const COLORING_THRESHOLD: usize = 256;
#[cfg(feature = "parallel")]
pub(super) const MIN_RAYON_BUCKET_SIZE: usize = 128;
#[cfg(feature = "parallel")]
pub(super) const MIN_RAYON_CHUNK_SIZE: usize = 64;

#[derive(Debug, Clone)]
pub(crate) struct ColorBuckets {
	pub(crate) order: Vec<usize>,
	pub(crate) ranges: Vec<(usize, usize)>,
	#[cfg(feature = "parallel")]
	pub(crate) max_bucket_len: usize,
}

/// Deterministic greedy graph coloring over dynamic body endpoints.
pub(crate) fn color_constraints(
	num_bodies: usize,
	is_dynamic: impl Fn(usize) -> bool,
	pairs: impl Iterator<Item = (usize, (usize, usize))>,
	expected_len: usize,
) -> ColorBuckets {
	if expected_len == 0 {
		return ColorBuckets {
			order: Vec::new(),
			ranges: Vec::new(),
			#[cfg(feature = "parallel")]
			max_bucket_len: 0,
		};
	}

	let mut body_masks: Vec<u64> = vec![0; num_bodies];
	let mut overflow_colors: Vec<Vec<u32>> = Vec::new();
	let mut stamp: Vec<u32> = Vec::new();
	let mut epoch: u32 = 0;

	let mut assigned: Vec<(usize, usize)> = Vec::with_capacity(expected_len);
	let mut color_counts: Vec<usize> = Vec::new();

	for (orig_idx, (ia, ib)) in pairs {
		let dyn_a = is_dynamic(ia);
		let dyn_b = is_dynamic(ib);

		let used_mask = (if dyn_a { body_masks[ia] } else { 0 }) | (if dyn_b { body_masks[ib] } else { 0 });

		let color = if used_mask != u64::MAX {
			let c = used_mask.trailing_ones() as usize;
			let bit = 1u64 << c;
			if dyn_a {
				body_masks[ia] |= bit;
			}
			if dyn_b {
				body_masks[ib] |= bit;
			}
			c
		} else {
			if overflow_colors.is_empty() {
				overflow_colors.resize_with(num_bodies, Vec::new);
			}
			epoch = epoch.wrapping_add(1);
			if epoch == 0 {
				stamp.fill(0);
				epoch = 1;
			}
			if dyn_a {
				for &c in &overflow_colors[ia] {
					let off = (c as usize) - 64;
					if off >= stamp.len() {
						stamp.resize(off + 1, 0);
					}
					stamp[off] = epoch;
				}
			}
			if dyn_b {
				for &c in &overflow_colors[ib] {
					let off = (c as usize) - 64;
					if off >= stamp.len() {
						stamp.resize(off + 1, 0);
					}
					stamp[off] = epoch;
				}
			}
			let mut off = 0usize;
			while off < stamp.len() && stamp[off] == epoch {
				off += 1;
			}
			let c = 64 + off;
			let c_u32 = c as u32;
			if dyn_a {
				overflow_colors[ia].push(c_u32);
			}
			if dyn_b {
				overflow_colors[ib].push(c_u32);
			}
			c
		};

		if color >= color_counts.len() {
			color_counts.resize(color + 1, 0);
		}
		color_counts[color] += 1;
		assigned.push((orig_idx, color));
	}

	let n = assigned.len();
	if n == 0 {
		return ColorBuckets {
			order: Vec::new(),
			ranges: Vec::new(),
			#[cfg(feature = "parallel")]
			max_bucket_len: 0,
		};
	}

	let num_colors = color_counts.len();
	let mut ranges = Vec::with_capacity(num_colors);
	let mut write_pos = Vec::with_capacity(num_colors);
	#[cfg(feature = "parallel")]
	let mut max_bucket_len = 0usize;
	let mut offset = 0usize;
	for &count in &color_counts {
		ranges.push((offset, offset + count));
		write_pos.push(offset);
		#[cfg(feature = "parallel")]
		if count > max_bucket_len {
			max_bucket_len = count;
		}
		offset += count;
	}

	let mut order = vec![0usize; n];
	for (orig_idx, color) in assigned {
		let pos = write_pos[color];
		order[pos] = orig_idx;
		write_pos[color] = pos + 1;
	}

	ColorBuckets {
		order,
		ranges,
		#[cfg(feature = "parallel")]
		max_bucket_len,
	}
}

/// Applies a permutation `perm` in-place to two parallel slices `a` and `b`.
pub(super) fn apply_permutation_in_place<A, B>(a: &mut [A], b: &mut [B], perm: &[usize]) {
	let n = perm.len();
	debug_assert_eq!(a.len(), n);
	debug_assert_eq!(b.len(), n);
	if n <= 1 {
		return;
	}

	let mut dest = vec![0usize; n];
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
