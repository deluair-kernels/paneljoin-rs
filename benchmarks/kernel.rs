use paneljoin_core::{Direction, Result, asof, radix_first};
use std::{fs, hint::black_box, io::Write, time::Instant};
fn measure(mut run: impl FnMut()) {
    run();
    for _ in 0..11 {
        let t = Instant::now();
        for _ in 0..64 {
            run();
        }
        println!("{}", t.elapsed().as_nanos());
    }
}
fn main() -> Result<()> {
    let bytes = fs::read("input.bin")?;
    let q: Vec<_> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|a| i64::from_ne_bytes(*a))
        .collect();
    let mut r = q.clone();
    r.sort_unstable();
    let mut out = vec![0; q.len()];
    let mut hash = vec![0; q.len()];
    measure(|| {
        asof(
            black_box(&r),
            black_box(&q),
            Direction::Backward,
            u64::MAX,
            &mut out,
        );
        black_box(&out);
    });
    measure(|| {
        radix_first(black_box(&q), &mut hash);
        black_box(&hash);
    });
    let mut f = std::io::BufWriter::new(fs::File::create("rust.bin")?);
    for i in out {
        f.write_all(&(i as u64).to_ne_bytes())?
    }
    for h in hash {
        f.write_all(&h.to_ne_bytes())?
    }
    f.flush()?;
    Ok(())
}
