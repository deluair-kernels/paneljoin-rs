//! Complete-case, in-memory least squares. Work in the retained left singular
//! basis so leverage adjustments never require an n-by-n hat matrix.
use crate::{
    Result,
    disk::{column, integers, projected},
};
use arrow_array::{Array, Float64Array};
use nalgebra::{DMatrix as Matrix, DVector as Vector};
use std::{collections::BTreeMap, io::Write, path::Path};

#[derive(Clone, Copy)]
pub enum Covariance<'a> {
    Hc(u8),
    Cluster(u8, &'a str),
    Hac(usize),
    Wild(usize, u64),
}

/// Fit with an intercept. Rank-deficient fits report minimum-norm coefficients.
pub fn ols(path: &Path, y: &str, x: &[&str], cov: Covariance, mut out: impl Write) -> Result<()> {
    let cluster = match cov {
        Covariance::Cluster(1..=3, name) => Some(name),
        Covariance::Cluster(..) | Covariance::Hc(4..) => {
            return Err("unsupported covariance".into());
        }
        _ => None,
    };
    let mut names = vec![y];
    names.extend_from_slice(x);
    let p = names.len();
    let mut data = Vec::new();
    let mut response = Vec::new();
    let mut groups: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    let mut dropped = 0;
    for b in projected(path, cluster.as_slice(), &names)? {
        let b = b?;
        let cols = names
            .iter()
            .map(|name| column::<Float64Array>(&b, name))
            .collect::<Result<Vec<_>>>()?;
        let ids = cluster.map(|name| integers(&b, name)).transpose()?;
        for i in 0..b.num_rows() {
            if cols.iter().any(|c| c.is_null(i) || c.value(i).is_nan()) {
                dropped += 1;
                continue;
            }
            if cols.iter().any(|c| !c.value(i).is_finite()) {
                return Err("infinite input".into());
            }
            if let Some(ids) = ids {
                groups.entry(ids.value(i)).or_default().push(response.len())
            }
            response.push(cols[0].value(i));
            data.push(1.);
            data.extend(cols[1..].iter().map(|c| c.value(i)));
        }
    }
    let n = response.len();
    if n < 2 {
        return Err("insufficient observations".into());
    }
    let y = Vector::from_vec(response);
    let design = Matrix::from_row_slice(n, p, &data);
    drop(data);
    let svd = design
        .try_svd(true, true, f64::EPSILON * 5., 10000)
        .ok_or("SVD did not converge")?;
    let s = svd.singular_values;
    let tol = s[0] * n.max(p) as f64 * f64::EPSILON;
    let rank = s.iter().take_while(|&&v| v > tol).count();
    if rank == 0 || rank == n {
        return Err("invalid rank or no residual degrees of freedom".into());
    }
    let u = svd.u.unwrap();
    let u = u.columns(0, rank);
    let mut map = svd.v_t.unwrap().rows(0, rank).transpose();
    for j in 0..rank {
        map.column_mut(j).scale_mut(1. / s[j])
    }
    let coef = u.transpose() * &y;
    let beta = &map * &coef;
    let e = y - u * coef;
    let h: Vec<_> = u.row_iter().map(|r| r.norm_squared()).collect();
    let mut meat = Matrix::zeros(rank, rank);
    match cov {
        Covariance::Hc(kind) => {
            let mut v = Vector::zeros(rank);
            for i in 0..n {
                let mut w = e[i] * e[i];
                if kind >= 2 {
                    if 1. - h[i] <= 1e-12 {
                        return Err("unit leverage".into());
                    }
                    w /= (1. - h[i]).powi(i32::from(kind) - 1);
                }
                for j in 0..rank {
                    v[j] = u[(i, j)]
                }
                meat.ger(w, &v, &v, 1.);
            }
            if kind == 1 {
                meat *= n as f64 / (n - rank) as f64
            }
        }
        Covariance::Cluster(kind, _) => {
            let g = groups.len() as f64;
            if g < 2. {
                return Err("need at least two clusters".into());
            }
            for rows in groups.values() {
                let ug = u.select_rows(rows);
                let mut v = ug.transpose() * e.select_rows(rows);
                if kind >= 2 {
                    // U_g' f(U_g U_g') = f(U_g' U_g) U_g'.
                    let eig = (ug.transpose() * ug).symmetric_eigen();
                    let mut score = eig.eigenvectors.transpose() * v;
                    for j in 0..rank {
                        let d = 1. - eig.eigenvalues[j];
                        if d <= 1e-12 {
                            return Err("singular cluster adjustment".into());
                        }
                        score[j] /= if kind == 2 { d.sqrt() } else { d };
                    }
                    v = eig.eigenvectors * score;
                }
                meat.ger(1., &v, &v, 1.);
            }
            meat *= match kind {
                1 => g / (g - 1.) * (n - 1) as f64 / (n - rank) as f64,
                2 => 1.,
                _ => (g - 1.) / g,
            };
        }
        Covariance::Hac(lags) => {
            if lags >= n {
                return Err("HAC lag must be below sample size".into());
            }
            let mut scores = u.into_owned();
            for mut col in scores.column_iter_mut() {
                col.component_mul_assign(&e)
            }
            meat = scores.transpose() * &scores;
            for lag in 1..=lags {
                let cross = scores.rows(lag, n - lag).transpose() * scores.rows(0, n - lag);
                meat += (cross.transpose() + cross) * (1. - lag as f64 / (lags + 1) as f64);
            }
        }
        Covariance::Wild(draws, mut seed) => {
            if draws < 2 || seed == 0 {
                return Err("wild bootstrap requires >=2 draws and nonzero seed".into());
            }
            let mut center = Vector::zeros(rank);
            let mut sample = e.clone();
            for b in 1..=draws {
                for i in 0..n {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    sample[i] = if seed >> 63 == 0 { e[i] } else { -e[i] };
                }
                let delta = u.transpose() * &sample - &center;
                center.axpy(1. / b as f64, &delta, 1.);
                meat.ger((b - 1) as f64 / b as f64, &delta, &delta, 1.);
            }
            meat /= (draws - 1) as f64;
        }
    }
    let variance = (&map * meat * map.transpose()).diagonal();
    let rss = e.norm_squared();
    if !rss.is_finite()
        || !beta.iter().all(|v| v.is_finite())
        || !variance.iter().all(|v| v.is_finite() && *v >= 0.)
    {
        return Err("nonfinite fit or invalid variance".into());
    }
    let max_h = h.into_iter().fold(0., f64::max);
    writeln!(
        out,
        "term,estimate,se,n,dropped,rank,columns,rss,max_leverage,condition"
    )?;
    for (j, name) in std::iter::once("_cons")
        .chain(x.iter().copied())
        .enumerate()
    {
        writeln!(
            out,
            "\"{}\",{},{},{n},{dropped},{rank},{p},{rss},{max_h},{}",
            name.replace('"', "\"\""),
            beta[j],
            variance[j].sqrt(),
            s[0] / s[rank - 1]
        )?;
    }
    out.flush()?;
    Ok(())
}
