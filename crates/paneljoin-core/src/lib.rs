//! Integer-keyed panel operations over Arrow IPC and Parquet.
mod disk;
mod fe;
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
        *s = mix((if FIRST { 0 } else { s.rotate_left(7) })
            ^ k as u32
            ^ ((k as u64 >> 32) as u32).wrapping_mul(0x9e3779b9));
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
    pub(super) unsafe fn hash<const FIRST: bool>(keys: &[i64], states: &mut [u32]) -> usize {
        let n = keys.len() / 4 * 4;
        // Each iteration reads four complete i64s and four disjoint states.
        unsafe {
            for i in (0..n).step_by(4) {
                let k = vld2q_u32(keys.as_ptr().add(i).cast());
                let p = states.as_mut_ptr().add(i);
                let h = if FIRST { vdupq_n_u32(0) } else { vld1q_u32(p) };
                let r = vorrq_u32(vshlq_n_u32::<7>(h), vshrq_n_u32::<25>(h));
                let mut x = veorq_u32(r, veorq_u32(k.0, vmulq_n_u32(k.1, 0x9e3779b9)));
                x = vmulq_n_u32(veorq_u32(x, vshrq_n_u32::<16>(x)), 0x7feb352d);
                x = vmulq_n_u32(veorq_u32(x, vshrq_n_u32::<15>(x)), 0x846ca68b);
                vst1q_u32(p, veorq_u32(x, vshrq_n_u32::<16>(x)));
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_bounds_and_ties() {
        let q = [i64::MIN, -7, -3, -1, 0, 1, 3, 7, i64::MAX];
        let r = [i64::MIN, -3, -3, 1, 1, 7, 7, i64::MAX];
        for n in 0..=r.len() {
            for dir in [Direction::Backward, Direction::Forward, Direction::Nearest] {
                for tol in [0, 2, u64::MAX] {
                    let mut out = [0; 9];
                    asof(&r[..n], &q, dir, tol, &mut out);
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
    fn hash_lanes_and_tail() {
        let keys = [i64::MIN, -2, -1, 0, 1, 2, 3, 4, i64::MAX];
        let mut h = [0; 9];
        for _ in 0..2 {
            radix_hash(&keys, &mut h)
        }
        for (k, v) in keys.into_iter().zip(h) {
            let mut scalar = [0];
            for _ in 0..2 {
                radix_hash(&[k], &mut scalar)
            }
            assert_eq!(scalar[0], v);
        }
    }
}
