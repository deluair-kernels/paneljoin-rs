use crate::{
    Result,
    disk::{batches, integers},
    radix_hash,
};
use rusqlite::{Connection, OptionalExtension, params};
use std::{io::Write, path::Path};

fn root(db: &Connection, mut v: i64) -> Result<(i64, i64)> {
    let mut read = db.prepare_cached("SELECT parent,weight FROM node WHERE id=?")?;
    let first = v;
    loop {
        let (parent, w): (Option<i64>, i64) =
            read.query_row([v], |r| Ok((r.get(0)?, r.get(1)?)))?;
        match parent {
            Some(p) => v = p,
            None => {
                if first != v {
                    db.prepare_cached("UPDATE node SET parent=? WHERE id=?")?
                        .execute([v, first])?;
                }
                return Ok((v, w));
            }
        }
    }
}

pub(super) fn run(
    db: &Connection,
    input: &Path,
    keys: &[&str],
    peel: bool,
    largest: bool,
    out: &mut impl Write,
) -> Result<()> {
    db.execute_batch(
        "CREATE TABLE node(id INTEGER PRIMARY KEY,d INTEGER,h INTEGER,k BLOB,
        degree INTEGER,parent INTEGER,weight INTEGER DEFAULT 1,UNIQUE(d,h,k));
        CREATE TABLE edge(i INTEGER,d INTEGER,v INTEGER,PRIMARY KEY(i,d)) WITHOUT ROWID;",
    )?;
    let mut intern = db.prepare(
        "INSERT INTO node(id,d,h,k,degree) VALUES(?,?,?,?,1)
        ON CONFLICT(d,h,k) DO UPDATE SET degree=degree+1 RETURNING id",
    )?;
    let mut link = db.prepare("INSERT INTO edge VALUES(?,?,?)")?;
    let mut base = 0i64;
    let mut tuple = Vec::new();
    let required: Vec<_> = keys.iter().flat_map(|s| s.split('+')).collect();
    for batch in batches(input, &required, None)? {
        let b = batch?;
        for (d, key) in keys.iter().enumerate() {
            let cols = key
                .split('+')
                .map(|s| integers(&b, s))
                .collect::<Result<Vec<_>>>()?;
            let mut h = vec![0; b.num_rows()];
            crate::radix_first(cols[0].values(), &mut h);
            for c in &cols[1..] {
                radix_hash(c.values(), &mut h)
            }
            for (j, hash) in h.into_iter().enumerate() {
                tuple.clear();
                for c in &cols {
                    tuple.extend(c.value(j).to_be_bytes());
                }
                let candidate = (base + j as i64) * keys.len() as i64 + d as i64 + 1;
                let v: i64 = intern.query_row(params![candidate, d, hash, tuple], |r| r.get(0))?;
                link.execute(params![base + j as i64, d, v])?;
            }
        }
        base += b.num_rows() as i64;
    }
    if peel {
        db.execute_batch(
            "CREATE INDEX bynode ON edge(v); CREATE INDEX singles ON node(id) WHERE degree=1;",
        )?;
        let mut one =
            db.prepare("SELECT i FROM edge WHERE v=(SELECT id FROM node WHERE degree=1 LIMIT 1)")?;
        let mut reduce = db.prepare(
            "UPDATE node SET degree=degree-1 WHERE id IN (SELECT v FROM edge WHERE i=?)",
        )?;
        let mut remove = db.prepare("DELETE FROM edge WHERE i=?")?;
        while let Some(i) = one.query_row([], |r| r.get::<_, i64>(0)).optional()? {
            reduce.execute([i])?;
            remove.execute([i])?;
        }
    }
    let mut scan = db.prepare("SELECT i,d,v FROM edge ORDER BY i,d")?;
    let mut rows = scan.query([])?;
    let mut leader = 0;
    let mut attach = db.prepare("UPDATE node SET parent=? WHERE id=?")?;
    let mut grow = db.prepare("UPDATE node SET weight=weight+? WHERE id=?")?;
    while let Some(r) = rows.next()? {
        let v: i64 = r.get(2)?;
        if r.get::<_, usize>(1)? == 0 {
            leader = v;
            continue;
        }
        let mut a = root(db, leader)?;
        let mut b = root(db, v)?;
        if a.0 == b.0 {
            continue;
        }
        if a.1 < b.1 {
            std::mem::swap(&mut a, &mut b)
        }
        attach.execute([a.0, b.0])?;
        grow.execute([b.1, a.0])?;
        leader = a.0;
    }
    db.execute_batch("CREATE TABLE component(i INTEGER PRIMARY KEY,c INTEGER)")?;
    let mut record = db.prepare("INSERT INTO component VALUES(?,?)")?;
    let mut first = db.prepare("SELECT i,v FROM edge WHERE d=0")?;
    let mut rows = first.query([])?;
    while let Some(r) = rows.next()? {
        record.execute([r.get::<_, i64>(0)?, root(db, r.get(1)?)?.0])?;
    }
    let keep: Option<i64> = if largest {
        db.query_row(
            "SELECT c FROM component GROUP BY c ORDER BY count(*) DESC,min(i) LIMIT 1",
            [],
            |r| r.get(0),
        )
        .optional()?
    } else {
        None
    };
    write!(out, "row,component")?;
    for j in 0..keys.len() {
        write!(out, ",fe{j}")?
    }
    writeln!(out)?;
    let mut emit = db.prepare(
        "SELECT i,d,v,c FROM edge JOIN component USING(i) WHERE ?1 IS NULL OR c=?1 ORDER BY i,d",
    )?;
    let mut rows = emit.query([keep])?;
    while let Some(r) = rows.next()? {
        let d: usize = r.get(1)?;
        if d == 0 {
            write!(out, "{},{}", r.get::<_, i64>(0)?, r.get::<_, i64>(3)?)?
        }
        write!(out, ",{}", r.get::<_, i64>(2)?)?;
        if d + 1 == keys.len() {
            writeln!(out)?
        }
    }
    Ok(())
}
