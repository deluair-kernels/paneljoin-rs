use paneljoin_core::{
    Direction::*, Result, asof_sorted, grouped_blocks, radix_pair, rolling_peer_sum,
};
use std::{fs, hint::black_box, io::Write, time::Instant};

fn read(name: &str) -> Result<Vec<i64>> {
    let bytes = fs::read(name)?;
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|a| i64::from_ne_bytes(*a))
        .collect())
}

fn batch<T: Send>(
    sizes: &[(usize, usize)],
    out: &mut [T],
    calls: usize,
    kernel: impl Fn(std::ops::Range<usize>, std::ops::Range<usize>, &mut [T]) + Sync,
) {
    grouped_blocks(sizes, 4, out, |left, right, part, dst| {
        for _ in 0..calls {
            let (mut a, mut b) = (left, right);
            for &(n, m) in part {
                kernel(a..a + n, b..b + m, &mut dst[a - left..a - left + n]);
                a += n;
                b += m;
            }
            black_box(&*dst);
        }
    })
}

fn main() -> Result<()> {
    let q = read("day.bin")?;
    let groups = read("industry.bin")?;
    let r = read("events.bin")?;
    let x: Vec<_> = read("ret.bin")?
        .iter()
        .map(|v| f64::from_bits(*v as u64))
        .collect();
    let sizes = read("sizes.bin")?;
    let sizes: Vec<_> = sizes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[n, m]| (n as usize, m as usize))
        .collect();
    let mut pos = vec![0; q.len()];
    let mut sums = vec![0.; q.len()];
    let mut hashes = vec![0; q.len()];
    for (op, name) in ["backward", "forward", "nearest", "rolling", "radix"]
        .iter()
        .enumerate()
    {
        let mut run = |calls| match op {
            4 => {
                batch(&sizes, &mut hashes, calls, |a, _, out| {
                    radix_pair(&groups[a.clone()], &q[a], out)
                });
                black_box(&hashes);
            }
            3 => {
                batch(&sizes, &mut sums, calls, |a, _, out| {
                    rolling_peer_sum(&q[a.clone()], &x[a], 30, out)
                });
                black_box(&sums);
            }
            _ => {
                batch(&sizes, &mut pos, calls, |a, b, out| {
                    asof_sorted(&r[b], &q[a], [Backward, Forward, Nearest][op], 5, out)
                });
                black_box(&pos);
            }
        };
        run(1);
        for _ in 0..9 {
            let start = Instant::now();
            run(10);
            println!("{}", start.elapsed().as_nanos());
        }
        let mut f = std::io::BufWriter::new(fs::File::create(format!("rust-{name}"))?);
        match op {
            4 => {
                for &v in &hashes {
                    f.write_all(&(v as f64).to_ne_bytes())?
                }
            }
            3 => {
                for &v in &sums {
                    f.write_all(&v.to_ne_bytes())?
                }
            }
            _ => {
                for &v in &pos {
                    f.write_all(&(v as isize as f64).to_ne_bytes())?
                }
            }
        }
        f.flush()?;
    }
    Ok(())
}
