pub(super) const COLORING_THRESHOLD: usize = 256;
pub(super) const MIN_RAYON_BUCKET_SIZE: usize = 128;
pub(super) const MIN_RAYON_CHUNK_SIZE: usize = 64;

#[derive(Debug, Clone)]
pub(super) struct ColorBuckets {
    pub(super) order: Vec<usize>,
    pub(super) ranges: Vec<(usize, usize)>,
    pub(super) max_bucket_len: usize,
}

/// Deterministic greedy graph coloring over dynamic body endpoints.
///
/// Static, kinematic, and sleeping bodies (`!is_dynamic(idx)`) are excluded from
/// conflict edges so thousands of dynamic bodies resting on a single static
/// floor do not form a clique. Uses a fast `u64` bitmask (`used.trailing_ones()`)
/// for colors `0..64` and falls back to a stamped `Vec<u32>` overflow list when
/// vertex degree reaches `>= 64` (zero `HashMap`/`HashSet`).
pub(super) fn color_constraints(
    num_bodies: usize,
    is_dynamic: impl Fn(usize) -> bool,
    pairs: impl Iterator<Item = (usize, (usize, usize))>,
    expected_len: usize,
) -> ColorBuckets {
    if expected_len == 0 {
        return ColorBuckets {
            order: Vec::new(),
            ranges: Vec::new(),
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

        let used_mask =
            (if dyn_a { body_masks[ia] } else { 0 }) | (if dyn_b { body_masks[ib] } else { 0 });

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
            max_bucket_len: 0,
        };
    }

    let num_colors = color_counts.len();
    let mut ranges = Vec::with_capacity(num_colors);
    let mut write_pos = Vec::with_capacity(num_colors);
    let mut max_bucket_len = 0usize;
    let mut offset = 0usize;
    for &count in &color_counts {
        ranges.push((offset, offset + count));
        write_pos.push(offset);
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
        max_bucket_len,
    }
}

/// Applies a permutation `perm` in-place to two parallel slices `a` and `b`
/// so that after completion, `a[i]` holds what was originally at `a[perm[i]]`.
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
