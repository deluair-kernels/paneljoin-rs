use paneljoin_core::{Direction, Engine, Operation, Result};
use std::{env, io, path::Path};
const USAGE: &str = "usage: paneljoin OP INPUT KEYS ...
asof INPUT KEYS TIME VALUE RIGHT backward|forward|nearest TOL
collapse|peers INPUT KEYS VALUE
rolling INPUT KEYS TIME VALUE BEFORE AFTER EXCLUDE_SELF
fe INPUT KEYS DROP_SINGLETONS LARGEST_ONLY";

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let a: Vec<_> = args.iter().map(String::as_str).collect();
    let mut time = "";
    let mut value = "";
    let op = match a.as_slice() {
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
    Engine::default().run(
        Path::new(a[1]),
        &a[2].split(',').collect::<Vec<_>>(),
        time,
        value,
        op,
        io::BufWriter::new(io::stdout().lock()),
    )
}
