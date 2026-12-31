use crate::{Direction, Result, radix_columns};
use arrow_array::{Array, Float64Array, Int64Array, RecordBatch, RecordBatchReader};
use arrow_schema::{DataType, Schema};
use parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder};
use rusqlite::{Connection, params};
use std::{fs::File, io::Write, path::Path};

pub enum Operation<'a> {
    Asof {
        right: &'a Path,
        direction: Direction,
        tolerance: u64,
    },
    Collapse,
    Rolling {
        before: i64,
        after: i64,
        exclude_self: bool,
    },
    Peers,
    FixedEffects {
        drop_singletons: bool,
        largest_only: bool,
    },
}

pub struct Engine {
    pub cache_mib: u32,
    pub radix_bits: u8,
}

impl Default for Engine {
    fn default() -> Self {
        Self {
            cache_mib: 64,
            radix_bits: 8,
        }
    }
}

impl Engine {
    /// Key expressions are integer column names, or interactions joined by '+' for FE.
    pub fn run(
        &self,
        input: &Path,
        keys: &[&str],
        time: &str,
        value: &str,
        op: Operation<'_>,
        mut out: impl Write,
    ) -> Result<()> {
        if keys.is_empty()
            || keys.iter().any(|s| s.is_empty())
            || self.radix_bits > 16
            || self.cache_mib == 0
        {
            return Err("invalid keys or cache/radix configuration".into());
        }
        let tmp = tempfile::tempdir()?;
        let mut db = Connection::open(tmp.path().join("panel"))?;
        db.execute_batch("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA temp_store=FILE; PRAGMA mmap_size=0;")?;
        db.pragma_update(None, "cache_size", -i64::from(self.cache_mib) * 1024)?;
        let tx = db.transaction()?;
        if let Operation::FixedEffects {
            drop_singletons,
            largest_only,
        } = op
        {
            crate::fe::run(&tx, input, keys, drop_singletons, largest_only, &mut out)?;
        } else {
            let timed = matches!(op, Operation::Asof { .. } | Operation::Rolling { .. });
            load(
                &tx,
                input,
                keys,
                timed.then_some(time),
                (!matches!(op, Operation::Asof { .. })).then_some(value),
                "a",
                self.radix_bits,
            )?;
            if let Operation::Asof {
                right,
                direction,
                tolerance,
            } = op
            {
                load(
                    &tx,
                    right,
                    keys,
                    Some(time),
                    Some(value),
                    "b",
                    self.radix_bits,
                )?;
                join(&tx, direction, tolerance, &mut out)?;
            } else {
                stats(&tx, keys, &op, &mut out)?;
            }
        }
        out.flush()?;
        Ok(())
    }
}

pub(crate) fn batches(
    path: &Path,
    integers: &[&str],
    value: Option<&str>,
) -> Result<Box<dyn RecordBatchReader>> {
    projected(path, integers, value.as_slice())
}
pub(crate) fn projected(
    path: &Path,
    integers: &[&str],
    values: &[&str],
) -> Result<Box<dyn RecordBatchReader>> {
    let project = |schema: &Schema| -> Result<Vec<usize>> {
        let mut indices = Vec::new();
        for (name, kind) in integers
            .iter()
            .map(|s| (*s, DataType::Int64))
            .chain(values.iter().map(|&s| (s, DataType::Float64)))
        {
            let i = schema.index_of(name)?;
            if schema.field(i).data_type() != &kind
                || schema.fields().iter().filter(|f| f.name() == name).count() != 1
            {
                return Err(format!("expected one {kind} column named {name}").into());
            }
            indices.push(i);
        }
        indices.sort_unstable();
        indices.dedup();
        Ok(indices)
    };
    let f = File::open(path)?;
    let gzip = path.extension().is_some_and(|s| s == "gz");
    let stem = path.with_extension("");
    let ext = if gzip { stem.as_path() } else { path }
        .extension()
        .and_then(|s| s.to_str());
    Ok(match ext {
        Some(kind @ ("csv" | "json" | "jsonl" | "ndjson")) => {
            return crate::text::reader(f, kind, gzip, integers, values);
        }
        Some("parquet" | "pq") => {
            let reader = ParquetRecordBatchReaderBuilder::try_new(f)?;
            let mask = ProjectionMask::roots(reader.parquet_schema(), project(reader.schema())?);
            Box::new(
                reader
                    .with_projection(mask)
                    .with_batch_size(65536)
                    .build()?,
            )
        }
        Some("arrows") => {
            let reader = arrow_ipc::reader::StreamReader::try_new(f, None)?;
            project(&reader.schema())?;
            Box::new(reader)
        }
        _ => {
            let reader = arrow_ipc::reader::FileReader::try_new(f, None)?;
            project(&reader.schema())?;
            Box::new(reader)
        }
    })
}

pub(crate) fn column<'a, T: Array + 'static>(b: &'a RecordBatch, name: &str) -> Result<&'a T> {
    b.column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref())
        .ok_or_else(|| {
            format!(
                "missing or mistyped column {name}, expected {}",
                std::any::type_name::<T>()
            )
            .into()
        })
}
pub(crate) fn integers<'a>(b: &'a RecordBatch, name: &str) -> Result<&'a Int64Array> {
    let c = column::<Int64Array>(b, name)?;
    if c.null_count() != 0 {
        return Err(format!("null in {name}").into());
    }
    Ok(c)
}

fn load(
    db: &Connection,
    path: &Path,
    keys: &[&str],
    time: Option<&str>,
    value: Option<&str>,
    table: &str,
    bits: u8,
) -> Result<()> {
    db.execute_batch(&format!("CREATE TABLE {table}(p INTEGER,k BLOB,t INTEGER,i INTEGER,x REAL,PRIMARY KEY(p,k,t,i)) WITHOUT ROWID;"))?;
    let mut put = db.prepare(&format!("INSERT INTO {table} VALUES(?,?,?,?,?)"))?;
    let mut id = 0i64;
    let mut k = Vec::with_capacity(keys.len() * 8);
    let mut required = keys.to_vec();
    required.extend(time);
    for batch in batches(path, &required, value)? {
        let b = batch?;
        let cols = keys
            .iter()
            .map(|s| integers(&b, s))
            .collect::<Result<Vec<_>>>()?;
        let t = time.map(|s| integers(&b, s)).transpose()?;
        let x = value.map(|s| column::<Float64Array>(&b, s)).transpose()?;
        let mut hashes = vec![0; b.num_rows()];
        radix_columns(
            &cols.iter().map(|c| c.values().as_ref()).collect::<Vec<_>>(),
            &mut hashes,
        );
        // Stable counting scatter keeps each spill range contiguous without
        // permuting the input columns or losing original row identities.
        let mut ends = vec![0usize; 1 << bits];
        for h in &mut hashes {
            *h &= (1 << bits) - 1;
            ends[*h as usize] += 1;
        }
        let mut sum = 0;
        for e in &mut ends {
            sum += *e;
            *e = sum
        }
        let mut order = vec![0; b.num_rows()];
        for (i, &h) in hashes.iter().enumerate().rev() {
            let end = &mut ends[h as usize];
            *end -= 1;
            order[*end] = i;
        }
        for j in order {
            k.clear();
            for c in &cols {
                k.extend(c.value(j).to_be_bytes());
            }
            let v = x
                .filter(|c| c.is_valid(j))
                .map(|c| c.value(j))
                .filter(|v| !v.is_nan());
            if v.is_some_and(|a| !a.is_finite()) {
                return Err("nonfinite measure".into());
            }
            put.execute(params![
                hashes[j],
                k,
                t.map_or(0, |c| c.value(j)),
                id + j as i64,
                v
            ])?;
        }
        id += b.num_rows() as i64;
    }
    Ok(())
}

fn join(db: &Connection, d: Direction, tol: u64, out: &mut impl Write) -> Result<()> {
    writeln!(out, "row,right_row,value")?;
    // Seek once per left group. Only the two bracketing quotes stay live.
    let mut groups = db.prepare("SELECT DISTINCT p,k FROM a ORDER BY p,k")?;
    let mut left = db.prepare("SELECT t,i FROM a WHERE p=? AND k=? ORDER BY t,i")?;
    let mut right = db.prepare("SELECT t,i,x FROM b WHERE p=? AND k=? ORDER BY t,i")?;
    let mut keys = groups.query([])?;
    while let Some(key) = keys.next()? {
        let p: i64 = key.get(0)?;
        let k = key.get_ref(1)?.as_blob()?;
        let mut probes = left.query(params![p, k])?;
        let mut quotes = right.query_map(params![p, k], |a| {
            Ok((
                a.get::<_, i64>(0)?,
                (a.get::<_, i64>(1)?, a.get::<_, Option<f64>>(2)?),
            ))
        })?;
        let mut before = None;
        let mut after = quotes.next().transpose()?;
        while let Some(r) = probes.next()? {
            let t: i64 = r.get(0)?;
            let id: i64 = r.get(1)?;
            while after.is_some_and(|(u, _)| u < t || (u == t && d != Direction::Forward)) {
                before = after;
                after = quotes.next().transpose()?;
            }
            match d.select(t, before, after, tol) {
                Some((j, x)) => {
                    write!(out, "{id},{j},")?;
                    if let Some(v) = x {
                        write!(out, "{v}")?
                    }
                    writeln!(out)?
                }
                None => writeln!(out, "{id},,")?,
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct Moments {
    n: i64,
    sum: f64,
    correction: f64,
    origin: f64,
    mean: f64,
    m2: f64,
}
impl Moments {
    fn change(&mut self, x: f64, sign: i64) {
        self.n += sign;
        if self.n == 0 {
            *self = Self::default();
            return;
        }
        let v = x * sign as f64;
        let s = self.sum + v;
        self.correction += if self.sum.abs() >= v.abs() {
            (self.sum - s) + v
        } else {
            (v - s) + self.sum
        };
        self.sum = s;
        // Welford in coordinates relative to the first surviving singleton.
        if self.n == 1 {
            self.origin = self.sum + self.correction;
            self.mean = 0.;
            self.m2 = 0.;
            return;
        }
        let x = x - self.origin;
        let delta = x - self.mean;
        self.mean += delta * sign as f64 / self.n as f64;
        self.m2 += delta * (x - self.mean) * sign as f64;
    }
    // Subtracting a dominant outlier can erase the entire residual variance.
    fn remove(&mut self, x: f64, id: i64, rebuild: &mut rusqlite::Statement) -> Result<()> {
        let old = self.m2;
        self.change(x, -1);
        if self.n > 1 && (self.m2 < old * 1e-6 || !self.m2.is_finite()) {
            *self = Self::default();
            let mut rows = rebuild.query([id])?;
            while let Some(row) = rows.next()? {
                self.change(row.get(0)?, 1)
            }
        }
        Ok(())
    }
    fn emit(self, out: &mut impl Write, min: Option<f64>, max: Option<f64>) -> Result<()> {
        let s = self.sum + self.correction;
        if !s.is_finite() || !self.m2.is_finite() {
            return Err("moment overflow".into());
        }
        write!(out, ",{},{}", self.n, s)?;
        let var = (self.n > 1).then(|| self.m2.max(0.) / (self.n - 1) as f64);
        for v in [
            (self.n > 0).then_some(s / self.n as f64),
            var,
            var.map(f64::sqrt),
            min,
            max,
            var.map(|v| (v / self.n as f64).sqrt()),
            max.zip(min).map(|(a, b)| a - b),
        ] {
            write!(out, ",")?;
            if let Some(x) = v {
                write!(out, "{x}")?
            }
        }
        writeln!(out)?;
        Ok(())
    }
}

fn stats(db: &Connection, keys: &[&str], op: &Operation, out: &mut impl Write) -> Result<()> {
    let collapse = matches!(op, Operation::Collapse);
    if collapse {
        for (i, key) in keys.iter().enumerate() {
            if i > 0 {
                write!(out, ",")?
            }
            write!(out, "\"{}\"", key.replace('"', "\"\""))?
        }
        write!(
            out,
            ",rows,missing,distinct,first,last,firstnm,lastnm,p25,median,p75,iqr"
        )?;
        db.execute_batch("CREATE INDEX quantiles ON a(p,k,x) WHERE x IS NOT NULL")?;
    } else {
        write!(out, "row")?
    }
    writeln!(out, ",count,sum,mean,variance,sd,min,max,semean,range")?;
    db.execute_batch("CREATE TABLE active(x REAL,i INTEGER,PRIMARY KEY(x,i)) WITHOUT ROWID;")?;
    let mut groups = db.prepare("SELECT p,k,count(*) FROM a GROUP BY p,k ORDER BY p,k")?;
    let mut g = groups.query([])?;
    let sql = "SELECT t,i,x FROM a WHERE p=? AND k=? ORDER BY t,i";
    let mut scan = db.prepare(sql)?;
    let mut enter = db.prepare(sql)?;
    let mut exit = db.prepare(sql)?;
    let mut add = db.prepare("INSERT INTO active VALUES(?,?)")?;
    let mut del = db.prepare("DELETE FROM active WHERE x=? AND i=?")?;
    let mut bounds = db.prepare(
        "SELECT (SELECT x FROM active WHERE i<>?1 ORDER BY x,i LIMIT 1),
        (SELECT x FROM active WHERE i<>?1 ORDER BY x DESC,i DESC LIMIT 1)",
    )?;
    let mut rebuild = db.prepare("SELECT x FROM active WHERE i<>?")?;
    let (lo, hi, loo) = match *op {
        Operation::Rolling {
            before,
            after,
            exclude_self,
        } if before >= 0 && after >= 0 => (before, after, exclude_self),
        Operation::Rolling { .. } => return Err("window widths must be nonnegative".into()),
        _ => (0, 0, !collapse),
    };
    while let Some(group) = g.next()? {
        let p: i64 = group.get(0)?;
        let k = group.get_ref(1)?.as_blob()?;
        let size: i64 = group.get(2)?;
        let mut m = Moments::default();
        let mut rows = scan.query(params![p, k])?;
        if collapse {
            let (mut first, mut last, mut firstnm, mut lastnm) = (None, None, None, None);
            let mut seen = false;
            while let Some(r) = rows.next()? {
                last = r.get::<_, Option<f64>>(2)?;
                if !seen {
                    first = last;
                    seen = true;
                }
                if let Some(v) = last {
                    firstnm.get_or_insert(v);
                    lastnm = last;
                    m.change(v, 1)
                }
            }
            // Inverse empirical CDF, averaging adjacent ranks at exact breaks.
            let mut sorted = db
                .prepare_cached("SELECT x FROM a WHERE p=? AND k=? AND x IS NOT NULL ORDER BY x")?;
            let mut values = sorted.query(params![p, k])?;
            let mut distinct = 0;
            let (mut min, mut max) = (None, None);
            let mut quantiles = [None; 3];
            for rank in 1..=m.n {
                let v: f64 = values.next()?.ok_or("missing ordered value")?.get(0)?;
                if max != Some(v) {
                    distinct += 1;
                }
                min.get_or_insert(v);
                for (j, q) in quantiles.iter_mut().enumerate() {
                    let pos = (j as i128 + 1) * i128::from(m.n);
                    if i128::from(rank) == pos / 4 + 1 {
                        *q = Some(if pos % 4 == 0 {
                            v.midpoint(max.unwrap())
                        } else {
                            v
                        });
                    }
                }
                max = Some(v);
            }
            for c in k.as_chunks::<8>().0 {
                write!(out, "{},", i64::from_be_bytes(*c))?
            }
            write!(out, "{size},{},{distinct}", size - m.n)?;
            let [q1, q2, q3] = quantiles;
            for v in [
                first,
                last,
                firstnm,
                lastnm,
                q1,
                q2,
                q3,
                q3.zip(q1).map(|(a, b)| a - b),
            ] {
                write!(out, ",")?;
                if let Some(x) = v {
                    write!(out, "{x}")?
                }
            }
            m.emit(out, min, max)?;
            continue;
        }
        db.execute("DELETE FROM active", [])?;
        let read = |r: &rusqlite::Row| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, Option<f64>>(2)?,
            ))
        };
        let mut upper = enter.query_map(params![p, k], read)?;
        let mut lower = exit.query_map(params![p, k], read)?;
        let mut u = upper.next().transpose()?;
        let mut l = lower.next().transpose()?;
        while let Some(r) = rows.next()? {
            let t: i64 = r.get(0)?;
            let id: i64 = r.get(1)?;
            while let Some((_, j, v)) = u.filter(|a| a.0 <= t.saturating_add(hi)) {
                if let Some(x) = v {
                    m.change(x, 1);
                    add.execute(params![x, j])?;
                }
                u = upper.next().transpose()?;
            }
            while let Some((_, j, v)) = l.filter(|a| a.0 < t.saturating_sub(lo)) {
                if let Some(x) = v {
                    del.execute(params![x, j])?;
                    m.remove(x, j, &mut rebuild)?;
                }
                l = lower.next().transpose()?;
            }
            let mut local = m;
            let exclude = r.get::<_, Option<f64>>(2)?.filter(|_| loo);
            if let Some(x) = exclude {
                local.remove(x, id, &mut rebuild)?;
            }
            let (min, max) =
                bounds.query_row([if loo { id } else { -1 }], |a| Ok((a.get(0)?, a.get(1)?)))?;
            write!(out, "{id}")?;
            local.emit(out, min, max)?;
        }
    }
    Ok(())
}
