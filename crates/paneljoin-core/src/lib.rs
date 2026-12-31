//! Integer-keyed panel operations over Arrow IPC, Parquet, CSV and JSON.
mod disk;
mod fe;
pub mod inference;
mod text;
pub use disk::{Engine, Operation};
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Direction {
    Backward,
    Forward,
    Nearest,
}

impl Direction {
    /// Candidates are (timestamp, payload). Equal distances favor the predecessor.
    pub fn select<T: Copy>(
        self,
        t: i64,
        before: Option<(i64, T)>,
        after: Option<(i64, T)>,
        tolerance: u64,
    ) -> Option<T> {
        let candidate = match (self, before, after) {
            (Self::Backward, _, _) => before,
            (Self::Forward, _, _) => after,
            (_, Some(a), Some(b)) if t.abs_diff(b.0) < t.abs_diff(a.0) => Some(b),
            _ => before.or(after),
        };
        candidate
            .filter(|a| t.abs_diff(a.0) <= tolerance)
            .map(|a| a.1)
    }
}

/// Return zero-based positions, with usize::MAX for unmatched probes.
/// The right slice must be sorted ascending. Duplicates retain input order.
pub fn asof(
    right: &[i64],
    probes: &[i64],
    direction: Direction,
    tolerance: u64,
    out: &mut [usize],
) {
    assert_eq!(out.len(), probes.len());

    #[cfg(all(
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    let start = if !right.is_empty() && direction != Direction::Nearest {
        // SAFETY: Advanced SIMD is mandatory on the supported arm64 hosts.
        unsafe { neon::search(right, probes, direction, tolerance, out) }
    } else {
        0
    };
    #[cfg(not(all(
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_endian = "little",
        target_feature = "neon"
    )))]
    let start = 0;
    for (&t, o) in probes[start..].iter().zip(&mut out[start..]) {
        let a = if direction == Direction::Forward {
            None
        } else {
            right
                .partition_point(|&x| x <= t)
                .checked_sub(1)
                .map(|i| (right[i], i))
        };
        let b = if direction == Direction::Backward {
            None
        } else {
            let i = right.partition_point(|&x| x < t);
            right.get(i).map(|&x| (x, i))
        };
        *o = direction.select(t, a, b, tolerance).unwrap_or(usize::MAX);
    }
}

/// Linear ASOF for two ascending slices in a single group. As with `asof`,
/// results are positions relative to the right slice, or usize::MAX.
#[inline]
pub fn asof_sorted(
    right: &[i64],
    probes: &[i64],
    direction: Direction,
    tolerance: u64,
    out: &mut [usize],
) {
    assert_eq!(out.len(), probes.len());
    // Peel the prefix without a predecessor and suffix without a
    // successor. The interior never needs a missing-side branch.
    let Some(&first) = right.first() else {
        out.fill(usize::MAX);
        return;
    };
    let last = right[right.len() - 1];
    let forward = direction == Direction::Forward;
    let start = probes.partition_point(|&t| if forward { t <= first } else { t < first });
    let end = probes.partition_point(|&t| if forward { t <= last } else { t < last });
    for (&t, o) in probes[..start].iter().zip(&mut out[..start]) {
        *o = if direction != Direction::Backward && first.abs_diff(t) <= tolerance {
            0
        } else {
            usize::MAX
        };
    }
    let interior = probes[start..end].iter().zip(&mut out[start..end]);
    match direction {
        Direction::Forward => {
            let mut j = 1;
            for (&t, o) in interior {
                while right[j] < t {
                    j += 1
                }
                *o = if right[j].wrapping_sub(t) as u64 <= tolerance {
                    j
                } else {
                    usize::MAX
                };
            }
        }
        Direction::Backward => {
            // Walk from the end so an equal timestamp immediately selects
            // the last duplicate, mirroring the forward lower bound.
            let mut j = right.len() - 1;
            for (&t, o) in interior.rev() {
                while right[j] > t {
                    j -= 1
                }
                *o = if t.wrapping_sub(right[j]) as u64 <= tolerance {
                    j
                } else {
                    usize::MAX
                };
            }
        }
        Direction::Nearest => {
            let mut j = 1;
            for (&t, o) in interior {
                while right[j] <= t {
                    j += 1
                }
                let a = t.wrapping_sub(right[j - 1]) as u64;
                let b = right[j].wrapping_sub(t) as u64;
                *o = if a.min(b) <= tolerance {
                    j - 1 + usize::from(b < a)
                } else {
                    usize::MAX
                };
            }
        }
    }
    for (&t, o) in probes[end..].iter().zip(&mut out[end..]) {
        *o = if !forward && last.abs_diff(t) <= tolerance {
            right.len() - 1
        } else {
            usize::MAX
        };
    }
}

/// Two-column specialization, keeping the intermediate hash in registers.
pub fn radix_pair(a: &[i64], b: &[i64], out: &mut [u32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    #[cfg(all(
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    // SAFETY: All three buffers have the same length, output is exclusive.
    let start = unsafe { neon::pair(a, b, out) };
    #[cfg(not(all(
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_endian = "little",
        target_feature = "neon"
    )))]
    let start = 0;
    for i in start..a.len() {
        out[i] = mix(mix(fold_key(a[i])).rotate_left(7) ^ fold_key(b[i]));
    }
}
fn fold_key(k: i64) -> u32 {
    k as u32 ^ ((k as u64 >> 32) as u32).wrapping_mul(0x9e3779b9)
}

fn mix(mut x: u32) -> u32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}

/// Fold one integer column into a batch of tuple hashes. Initialize states to zero.
pub fn radix_hash(keys: &[i64], states: &mut [u32]) {
    fold::<false>(keys, states)
}

/// Hash the first column, overwriting any prior state.
pub fn radix_first(keys: &[i64], states: &mut [u32]) {
    fold::<true>(keys, states)
}

fn fold<const FIRST: bool>(keys: &[i64], states: &mut [u32]) {
    assert_eq!(keys.len(), states.len());
    #[cfg(all(
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    let start = unsafe { neon::hash::<FIRST>(keys, states) };
    #[cfg(not(all(
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_endian = "little",
        target_feature = "neon"
    )))]
    let start = 0;
    for (&k, s) in keys[start..].iter().zip(&mut states[start..]) {
        *s = mix((if FIRST { 0 } else { s.rotate_left(7) }) ^ fold_key(k));
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_pointer_width = "64",
    target_endian = "little",
    target_feature = "neon"
))]
mod neon {
    use super::Direction;
    use std::arch::aarch64::*;
    #[target_feature(enable = "neon")]
    unsafe fn step(p: *const i64, h: uint32x4_t) -> uint32x4_t {
        // SAFETY: caller supplies four complete little-endian keys.
        let k = unsafe { vld2q_u32(p.cast()) };
        let r = vorrq_u32(vshlq_n_u32::<7>(h), vshrq_n_u32::<25>(h));
        let mut x = veorq_u32(r, veorq_u32(k.0, vmulq_n_u32(k.1, 0x9e3779b9)));
        x = vmulq_n_u32(veorq_u32(x, vshrq_n_u32::<16>(x)), 0x7feb352d);
        x = vmulq_n_u32(veorq_u32(x, vshrq_n_u32::<15>(x)), 0x846ca68b);
        veorq_u32(x, vshrq_n_u32::<16>(x))
    }
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn pair(a: &[i64], b: &[i64], out: &mut [u32]) -> usize {
        let n = a.len() / 4 * 4;
        // SAFETY: i+4 <= n <= length of each slice.
        unsafe {
            for i in (0..n).step_by(4) {
                let h = step(a.as_ptr().add(i), vdupq_n_u32(0));
                vst1q_u32(out.as_mut_ptr().add(i), step(b.as_ptr().add(i), h));
            }
        }
        n
    }
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn hash<const FIRST: bool>(keys: &[i64], states: &mut [u32]) -> usize {
        let n = keys.len() / 4 * 4;
        // Each iteration reads four complete i64s and four disjoint states.
        unsafe {
            for i in (0..n).step_by(4) {
                let p = states.as_mut_ptr().add(i);
                let h = if FIRST { vdupq_n_u32(0) } else { vld1q_u32(p) };
                vst1q_u32(p, step(keys.as_ptr().add(i), h));
            }
        }
        n
    }
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn search(
        r: &[i64],
        q: &[i64],
        dir: Direction,
        tol: u64,
        out: &mut [usize],
    ) -> usize {
        const LANES: usize = 8;
        let n = q.len() / LANES * LANES;
        let back = dir == Direction::Backward;
        for i in (0..n).step_by(LANES) {
            let mut base = [vdupq_n_u64(0); LANES / 2];
            // SAFETY: n is rounded down to complete probe blocks.
            let t: [int64x2_t; LANES / 2] =
                std::array::from_fn(|j| unsafe { vld1q_s64(q.as_ptr().add(i + j * 2)) });
            let mut len = r.len();
            while len > 0 {
                let step = len.div_ceil(2);
                for j in 0..LANES / 2 {
                    let pos = vaddq_u64(base[j], vdupq_n_u64(step as u64 - 1));
                    // SAFETY: base + len <= r.len() for each lane. Advancing
                    // by ceil(len/2) leaves floor(len/2) searchable elements.
                    let a = unsafe { *r.get_unchecked(vgetq_lane_u64::<0>(pos) as usize) };
                    let b = unsafe { *r.get_unchecked(vgetq_lane_u64::<1>(pos) as usize) };
                    let x = vsetq_lane_s64::<1>(b, vdupq_n_s64(a));
                    let mask = if back {
                        vcleq_s64(x, t[j])
                    } else {
                        vcltq_s64(x, t[j])
                    };
                    base[j] = vaddq_u64(base[j], vandq_u64(mask, vdupq_n_u64(step as u64)));
                }
                len /= 2;
            }
            for (j, v) in base.into_iter().enumerate() {
                let p = vsubq_u64(v, vdupq_n_u64(back as u64));
                // SAFETY: output length equals probe length, with 64-bit usize.
                unsafe { vst1q_u64(out.as_mut_ptr().add(i + 2 * j).cast(), p) };
            }
            if !back || tol != u64::MAX {
                for j in i..i + LANES {
                    if r.get(out[j]).is_none_or(|&x| x.abs_diff(q[j]) > tol) {
                        out[j] = usize::MAX;
                    }
                }
            }
        }
        n
    }
}

/// Hash columnar keys without allocating intermediate columns.
pub fn radix_columns(columns: &[&[i64]], out: &mut [u32]) {
    match columns {
        [] => out.fill(0),
        [a] => radix_first(a, out),
        [a, b, rest @ ..] => {
            radix_pair(a, b, out);
            for c in rest {
                radix_hash(c, out)
            }
        }
    }
}

/// Sums for prior observations within a closed trailing interval. Excludes
/// only the current row, including later peers at the same timestamp.
/// Requires ascending time and finite, nonmissing values.
#[inline]
pub fn rolling_peer_sum(time: &[i64], values: &[f64], width: u64, out: &mut [f64]) {
    assert_eq!(time.len(), values.len());
    assert_eq!(time.len(), out.len());
    let (mut l, mut sum) = (0, 0.);
    for (i, &t) in time.iter().enumerate() {
        // Add the current observation unconditionally. A run of equal
        // timestamps is finalized together at its last row.
        sum += values[i];
        while l < i && t.wrapping_sub(time[l]) as u64 > width {
            sum -= values[l];
            l += 1;
        }
        out[i] = sum - values[i];
        if i > 0 && time[i - 1] == t && time.get(i + 1) != Some(&t) {
            let mut j = i;
            while j > 0 && time[j - 1] == t {
                j -= 1;
                out[j] = sum - values[j];
            }
        }
    }
}

/// Run independent, contiguous group blocks on up to `workers` threads.
/// Each pair gives the left and right row counts for one group. The callback
/// receives the first global left/right offsets, local group sizes and an
/// exclusive left output slice. Blocks can be reused for several passes.
pub fn grouped_blocks<T: Send>(
    sizes: &[(usize, usize)],
    workers: usize,
    out: &mut [T],
    kernel: impl Fn(usize, usize, &[(usize, usize)], &mut [T]) + Sync,
) {
    assert!(workers > 0);
    if sizes.is_empty() {
        assert!(out.is_empty());
        return;
    }
    let kernel = &kernel;
    std::thread::scope(|scope| {
        let (mut a, mut b) = (0, 0);
        let mut tail = out;
        let chunk = sizes.len().div_ceil(workers);
        for part in sizes.chunks(chunk) {
            let (left, right) = part.iter().fold((0, 0), |(a, b), &(n, m)| (a + n, b + m));
            let (block, rest) = tail.split_at_mut(left);
            tail = rest;
            if tail.is_empty() {
                kernel(a, b, part, block);
            } else {
                scope.spawn(move || kernel(a, b, part, block));
            }
            a += left;
            b += right;
        }
        assert!(tail.is_empty());
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disjoint_blocks() {
        let sizes = [(1, 4), (3, 5), (0, 2), (2, 0), (1, 1)];
        for workers in [1, 2, 3, 4, 5, 10] {
            let mut out = [0; 7];
            grouped_blocks(&sizes, workers, &mut out, |a, mut b, part, dst| {
                let mut pos = 0;
                for &(n, m) in part {
                    dst[pos..pos + n].fill(a + pos + b);
                    pos += n;
                    b += m;
                }
            });
            assert_eq!(out, [0, 5, 5, 5, 15, 15, 17]);
        }
    }
    #[test]
    fn rolling_peers() {
        let mut sums = [0.; 5];
        rolling_peer_sum(
            &[i64::MIN, 1, 1, 3, i64::MAX],
            &[1., 2., 3., 4., 5.],
            2,
            &mut sums,
        );
        assert_eq!(sums, [0., 3., 2., 5., 0.]);
    }
    #[test]
    fn all_bounds_and_ties() {
        let q = [i64::MIN, -7, -3, -1, 0, 1, 3, 7, i64::MAX];
        let r = [i64::MIN, -3, -3, 1, 1, 7, 7, i64::MAX];
        for n in 0..=r.len() {
            for dir in [Direction::Backward, Direction::Forward, Direction::Nearest] {
                for tol in [0, 2, u64::MAX] {
                    let mut out = [0; 9];
                    asof(&r[..n], &q, dir, tol, &mut out);
                    let mut merged = [0; 9];
                    asof_sorted(&r[..n], &q, dir, tol, &mut merged);
                    assert_eq!(merged, out);
                    for (&t, j) in q.iter().zip(out) {
                        let a = (0..n).rev().find(|&i| r[i] <= t);
                        let b = (0..n).find(|&i| r[i] >= t);
                        let expected = match dir {
                            Direction::Backward => a,
                            Direction::Forward => b,
                            Direction::Nearest => {
                                a.into_iter().chain(b).min_by_key(|&i| r[i].abs_diff(t))
                            }
                        };
                        assert_eq!(
                            j,
                            expected
                                .filter(|&i| r[i].abs_diff(t) <= tol)
                                .unwrap_or(usize::MAX)
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn sorted_matches_binary_with_duplicate_runs() {
        let probes: Vec<_> = (-70..70).map(|v| v / 3).collect();
        for n in 0..100 {
            let mut right: Vec<_> = (0..n).map(|i| ((i * i + 17 * n) % 37) - 18).collect();
            right.sort_unstable();
            for direction in [Direction::Forward, Direction::Backward, Direction::Nearest] {
                for tol in [0, 1, 5, u64::MAX] {
                    let mut merged = vec![0; probes.len()];
                    let mut binary = merged.clone();
                    asof_sorted(&right, &probes, direction, tol, &mut merged);
                    asof(&right, &probes, direction, tol, &mut binary);
                    assert_eq!(merged, binary);
                }
            }
        }
    }
    #[test]
    fn hash_lanes_and_tail() {
        let keys = [i64::MIN, -2, -1, 0, 1, 2, 3, 4, i64::MAX];
        let mut h = [0; 9];
        for _ in 0..2 {
            radix_hash(&keys, &mut h)
        }
        let mut pair = [0; 9];
        radix_pair(&keys, &keys, &mut pair);
        assert_eq!(pair, h);
        for (k, v) in keys.into_iter().zip(h) {
            let mut scalar = [0];
            for _ in 0..2 {
                radix_hash(&[k], &mut scalar)
            }
            assert_eq!(scalar[0], v);
        }
    }
}
