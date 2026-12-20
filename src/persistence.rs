use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::bm25::{Bm25Index, Posting};
use crate::vector::exact::ExactVectorIndex;

const MAGIC: &[u8; 4] = b"HSEI";

fn write_u32(w: &mut impl Write, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_f32(w: &mut impl Write, v: f32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_f32(r: &mut impl Read) -> std::io::Result<f32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

pub fn save_index(path: &Path, bm25: &Bm25Index, vecs: &ExactVectorIndex) -> Result<(), String> {
    let file = File::create(path).map_err(|e| e.to_string())?;
    let mut w = BufWriter::new(file);
    (|| -> std::io::Result<()> {
        w.write_all(MAGIC)?;
        write_u32(&mut w, bm25.doc_lengths.len() as u32)?;
        write_u32(&mut w, vecs.dim as u32)?;
        for &dl in &bm25.doc_lengths {
            write_u32(&mut w, dl)?;
        }
        write_u32(&mut w, bm25.postings.len() as u32)?;
        for (term, plist) in &bm25.postings {
            let tb = term.as_bytes();
            write_u32(&mut w, tb.len() as u32)?;
            w.write_all(tb)?;
            write_u32(&mut w, plist.len() as u32)?;
            for p in plist {
                write_u32(&mut w, p.doc_id)?;
                write_u32(&mut w, p.tf)?;
            }
        }
        for &v in &vecs.data {
            write_f32(&mut w, v)?;
        }
        w.flush()
    })()
    .map_err(|e| format!("save index failed: {}", e))
}

pub fn load_index(path: &Path) -> Result<(Bm25Index, ExactVectorIndex), String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut r = BufReader::new(file);
    (|| -> std::io::Result<(Bm25Index, ExactVectorIndex)> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad magic"));
        }
        let n_docs = read_u32(&mut r)? as usize;
        let dim = read_u32(&mut r)? as usize;
        let mut bm25 = Bm25Index::default();
        bm25.doc_lengths.reserve(n_docs);
        for _ in 0..n_docs {
            bm25.doc_lengths.push(read_u32(&mut r)?);
        }
        bm25.finalize();

        let n_terms = read_u32(&mut r)? as usize;
        for _ in 0..n_terms {
            let tlen = read_u32(&mut r)? as usize;
            let mut tb = vec![0u8; tlen];
            r.read_exact(&mut tb)?;
            let term = String::from_utf8_lossy(&tb).into_owned();
            let plen = read_u32(&mut r)? as usize;
            let mut plist = Vec::with_capacity(plen);
            for _ in 0..plen {
                plist.push(Posting {
                    doc_id: read_u32(&mut r)?,
                    tf: read_u32(&mut r)?,
                });
            }
            bm25.postings.insert(term, plist);
        }

        let mut vecs = ExactVectorIndex { dim, data: vec![0.0; n_docs * dim] };
        for slot in &mut vecs.data {
            *slot = read_f32(&mut r)?;
        }
        Ok((bm25, vecs))
    })()
    .map_err(|e| format!("load index failed: {}", e))
}
