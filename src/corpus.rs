use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Document {
    pub id: u32,
    pub title: String,
    pub body: String,
}

fn parse_csv_fields(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();

    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    cur.push('"');
                    chars.next();
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' {
            in_quotes = true;
        } else if c == ',' {
            fields.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    fields.push(cur);
    fields
}

pub fn load_ag_news_csv(path: &Path, limit: usize) -> Result<Vec<Document>, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let reader = BufReader::new(file);
    let mut docs = Vec::with_capacity(limit.min(120_000));

    for (idx, line_res) in reader.lines().enumerate() {
        if docs.len() >= limit {
            break;
        }
        let line = line_res.map_err(|e| format!("read line {}: {}", idx, e))?;
        if line.trim().is_empty() {
            continue;
        }
        let fields = parse_csv_fields(&line);
        if fields.len() >= 3 {
            docs.push(Document {
                id: docs.len() as u32,
                title: fields[1].trim().to_string(),
                body: fields[2].replace("\\", " "),
            });
        } else if fields.len() == 2 {
            docs.push(Document {
                id: docs.len() as u32,
                title: fields[0].trim().to_string(),
                body: fields[1].trim().to_string(),
            });
        }
    }
    Ok(docs)
}
