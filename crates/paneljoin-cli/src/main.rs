use paneljoin_core::{Direction, Engine, Operation, Result};
use std::{env, io, path::Path};
const USAGE: &str = "usage: paneljoin OP INPUT KEYS ...
asof INPUT KEYS TIME VALUE RIGHT backward|forward|nearest TOL
collapse|peers INPUT KEYS VALUE
rolling INPUT KEYS TIME VALUE BEFORE AFTER EXCLUDE_SELF
fe INPUT KEYS DROP_SINGLETONS LARGEST_ONLY
ols INPUT Y X1,X2 hc0|hc1|hc2|hc3|crv1:ID|crv2:ID|crv3:ID|hac:LAGS|wild:DRAWS:SEED";

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let a: Vec<_> = args.iter().map(String::as_str).collect();
    let mut time = "";
    let mut value = "";
    let op = match a.as_slice() {
        ["ols", path, y, x, mode] => {
            use paneljoin_core::inference::{Covariance::*, ols};
            let cov = match mode.split(':').collect::<Vec<_>>().as_slice() {
                ["hc0"] => Hc(0),
                ["hc1"] => Hc(1),
                ["hc2"] => Hc(2),
                ["hc3"] => Hc(3),
                ["crv1", id] => Cluster(1, id),
                ["crv2", id] => Cluster(2, id),
                ["crv3", id] => Cluster(3, id),
                ["hac", lags] => Hac(lags.parse()?),
                ["wild", draws, seed] => Wild(draws.parse()?, seed.parse()?),
                _ => return Err(USAGE.into()),
            };
            return ols(
                Path::new(path),
                y,
                &x.split(',').collect::<Vec<_>>(),
                cov,
                io::stdout().lock(),
            );
        }
        ["asof", _, _, t, x, right, dir, tol] => {
            time = t;
            value = x;
            let direction = match *dir {
                "backward" => Direction::Backward,
                "forward" => Direction::Forward,
                "nearest" => Direction::Nearest,
                _ => return Err("invalid direction".into()),
            };
            Operation::Asof {
                right: Path::new(right),
                direction,
                tolerance: tol.parse()?,
            }
        }
        ["collapse", _, _, x] => {
            value = x;
            Operation::Collapse
        }
        ["peers", _, _, x] => {
            value = x;
            Operation::Peers
        }
        ["rolling", _, _, t, x, b, f, loo] => {
            time = t;
            value = x;
            Operation::Rolling {
                before: b.parse()?,
                after: f.parse()?,
                exclude_self: loo.parse()?,
            }
        }
        ["fe", _, _, drop, largest] => Operation::FixedEffects {
            drop_singletons: drop.parse()?,
            largest_only: largest.parse()?,
        },
        _ => return Err(USAGE.into()),
    };
    let mut engine = Engine::default();
    if let Ok(cache) = env::var("PANELJOIN_CACHE_MIB") {
        engine.cache_mib = cache.parse()?
    }
    if let Ok(bits) = env::var("PANELJOIN_RADIX_BITS") {
        engine.radix_bits = bits.parse()?
    }
    engine.run(
        Path::new(a[1]),
        &a[2].split(',').collect::<Vec<_>>(),
        time,
        value,
        op,
        io::BufWriter::new(io::stdout().lock()),
    )
}
