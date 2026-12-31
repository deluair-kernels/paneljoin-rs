//! Project text records into the same typed batches as the columnar readers.
use crate::Result;
use arrow_array::{
    ArrayRef, Float64Array, Int64Array, RecordBatch, RecordBatchIterator, RecordBatchReader,
};
use arrow_schema::{ArrowError, DataType, Field, Schema};
use flate2::read::MultiGzDecoder;
use serde::de::{Deserializer, SeqAccess, Visitor};
use serde_json::Value;
use std::{
    fmt,
    fs::File,
    io::{BufReader, Read},
    sync::{Arc, mpsc},
};

const BATCH: usize = 16384;
struct JsonArray(mpsc::SyncSender<serde_json::Result<Value>>);
impl<'de> Visitor<'de> for JsonArray {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("array of objects")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<(), A::Error> {
        while let Some(row) = seq.next_element()? {
            self.0.send(Ok(row)).map_err(serde::de::Error::custom)?;
        }
        Ok(())
    }
}

enum Source {
    Csv(csv::Reader<Box<dyn Read>>, Vec<usize>, csv::StringRecord),
    Json(Box<dyn Iterator<Item = serde_json::Result<Value>>>),
}

pub fn reader(
    file: File,
    ext: &str,
    gzip: bool,
    keys: &[&str],
    values: &[&str],
) -> Result<Box<dyn RecordBatchReader>> {
    let input: Box<dyn Read + Send> = if gzip {
        Box::new(MultiGzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let mut fields = vec![];
    for (names, ty) in [(keys, DataType::Int64), (values, DataType::Float64)] {
        for &name in names {
            if let Some(f) = fields.iter().find(|f: &&Field| f.name() == name) {
                if f.data_type() != &ty {
                    return Err(format!("conflicting types for {name}").into());
                }
            } else {
                fields.push(Field::new(name, ty.clone(), ty == DataType::Float64));
            }
        }
    }
    let n = fields
        .iter()
        .filter(|f| f.data_type() == &DataType::Int64)
        .count();
    let names: Vec<_> = fields.iter().map(|f| f.name().clone()).collect();
    let schema = Arc::new(Schema::new(fields));
    let mut source = match ext {
        "csv" => {
            let mut r = csv::Reader::from_reader(input as Box<dyn Read>);
            let h = r.headers()?;
            let mut indices = Vec::new();
            for name in &names {
                let mut it = h.iter().enumerate().filter(|(_, s)| *s == name);
                indices.push(it.next().ok_or_else(|| format!("missing column {name}"))?.0);
                if it.next().is_some() {
                    return Err(format!("duplicate column {name}").into());
                }
            }
            Source::Csv(r, indices, csv::StringRecord::new())
        }
        "json" => {
            // serde's sequence visitor consumes the outer array incrementally.
            let (tx, rx) = mpsc::sync_channel(256);
            std::thread::spawn(move || {
                let mut de = serde_json::Deserializer::from_reader(BufReader::new(input));
                if let Err(e) = de
                    .deserialize_seq(JsonArray(tx.clone()))
                    .and_then(|_| de.end())
                {
                    let _ = tx.send(Err(e));
                }
            });
            Source::Json(Box::new(rx.into_iter()))
        }
        _ => Source::Json(Box::new(
            serde_json::Deserializer::from_reader(BufReader::new(input)).into_iter(),
        )),
    };
    let layout = schema.clone();
    let mut row = 0;
    let mut next =
        move || -> Result<Option<RecordBatch>> {
            let mut ints = vec![Vec::<i64>::new(); n];
            let mut floats = vec![Vec::<Option<f64>>::new(); names.len() - n];
            let start = row;
            for _ in 0..BATCH {
                let push = |j: usize,
                            s: &str,
                            ints: &mut [Vec<i64>],
                            floats: &mut [Vec<Option<f64>>]|
                 -> Result<()> {
                    let s = s.trim();
                    if j < n {
                        ints[j].push(
                            s.parse()
                                .map_err(|_| format!("invalid integer in {}", names[j]))?,
                        );
                    } else {
                        let x = if matches!(s, "" | ".")
                            || ["NA", "N/A", "null", "nan"]
                                .iter()
                                .any(|m| s.eq_ignore_ascii_case(m))
                        {
                            None
                        } else {
                            Some(
                                s.parse()
                                    .map_err(|_| format!("invalid number in {}", names[j]))?,
                            )
                        };
                        floats[j - n].push(x);
                    }
                    Ok(())
                };
                match &mut source {
                    Source::Csv(r, idx, record) => {
                        if !r.read_record(record)? {
                            break;
                        }
                        for (j, &i) in idx.iter().enumerate() {
                            push(j, &record[i], &mut ints, &mut floats)?
                        }
                    }
                    Source::Json(it) => {
                        let Some(v) = it.next().transpose()? else {
                            break;
                        };
                        let obj = v.as_object().ok_or("expected JSON object")?;
                        for (j, name) in names.iter().enumerate() {
                            match obj
                                .get(name)
                                .ok_or_else(|| format!("absent field {name}"))?
                            {
                                Value::Number(x) => {
                                    if j < n {
                                        ints[j].push(x.as_i64().ok_or_else(|| {
                                            format!("expected integer in {name}")
                                        })?);
                                    } else {
                                        floats[j - n].push(Some(x.as_f64().ok_or_else(|| {
                                            format!("expected number in {name}")
                                        })?));
                                    }
                                }
                                Value::String(x) => push(j, x, &mut ints, &mut floats)?,
                                Value::Null => push(j, "", &mut ints, &mut floats)?,
                                _ => return Err(format!("invalid field {name}").into()),
                            }
                        }
                    }
                }
                row += 1;
            }
            if row == start {
                return Ok(None);
            }
            let cols = ints
                .into_iter()
                .map(|v| Arc::new(Int64Array::from(v)) as ArrayRef)
                .chain(
                    floats
                        .into_iter()
                        .map(|v| Arc::new(Float64Array::from(v)) as ArrayRef),
                )
                .collect();
            Ok(Some(RecordBatch::try_new(layout.clone(), cols)?))
        };
    let batches = std::iter::from_fn(move || {
        next()
            .transpose()
            .map(|r| r.map_err(|e| ArrowError::ParseError(e.to_string())))
    });
    Ok(Box::new(RecordBatchIterator::new(batches, schema)))
}
