use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::tokenizer::tokenize;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Posting {
    pub doc_id: u32,
    pub tf: u32,
}

#[derive(Debug, Clone)]
pub struct Bm25Index {
    pub postings: HashMap<String, Vec<Posting>>,
    pub doc_lengths: Vec<u32>,
    pub avg_dl: f32,
    pub k1: f32,
    pub b: f32,
}

#[derive(Copy, Clone, PartialEq)]
struct ScoredDoc {
    doc_id: u32,
    score: f32,
}

impl Eq for ScoredDoc {}

impl Ord for ScoredDoc {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed for min-heap
        other.score.total_cmp(&self.score).then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

impl PartialOrd for ScoredDoc {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Default for Bm25Index {
    fn default() -> Self {
        Self::new(1.2, 0.75)
    }
}

impl Bm25Index {
    pub fn new(k1: f32, b: f32) -> Self {
        Self {
            postings: HashMap::new(),
            doc_lengths: Vec::new(),
            avg_dl: 0.0,
            k1,
            b,
        }
    }

    pub fn add_document(&mut self, text: &str) -> u32 {
        let doc_id = self.doc_lengths.len() as u32;
        let tokens = tokenize(text);
        let dl = tokens.len() as u32;
        self.doc_lengths.push(dl);

        let mut tf_map: HashMap<String, u32> = HashMap::new();
        for tok in tokens {
            *tf_map.entry(tok).or_insert(0) += 1;
        }
        for (term, tf) in tf_map {
            self.postings.entry(term).or_default().push(Posting { doc_id, tf });
        }
        doc_id
    }

    pub fn finalize(&mut self) {
        if self.doc_lengths.is_empty() {
            self.avg_dl = 0.0;
        } else {
            let total: u64 = self.doc_lengths.iter().map(|&l| l as u64).sum();
            self.avg_dl = total as f32 / self.doc_lengths.len() as f32;
        }
    }

    pub fn search(&self, query: &str, top_k: usize) -> Vec<(u32, f32)> {
        if top_k == 0 || self.doc_lengths.is_empty() {
            return Vec::new();
        }
        let n = self.doc_lengths.len() as f32;
        let avgdl = self.avg_dl.max(1.0);
        let mut q_terms = tokenize(query);
        q_terms.sort();
        q_terms.dedup();

        let mut scores: HashMap<u32, f32> = HashMap::new();
        for term in q_terms {
            if let Some(plist) = self.postings.get(&term) {
                let df = plist.len() as f32;
                let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
                for p in plist {
                    let dl = self.doc_lengths[p.doc_id as usize] as f32;
                    let tf = p.tf as f32;
                    let denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl));
                    let contribution = idf * ((tf * (self.k1 + 1.0)) / denom);
                    *scores.entry(p.doc_id).or_insert(0.0) += contribution;
                }
            }
        }

        let mut heap: BinaryHeap<ScoredDoc> = BinaryHeap::with_capacity(top_k + 1);
        for (doc_id, score) in scores {
            if heap.len() < top_k {
                heap.push(ScoredDoc { doc_id, score });
            } else if let Some(min_top) = heap.peek() {
                if score > min_top.score {
                    heap.pop();
                    heap.push(ScoredDoc { doc_id, score });
                }
            }
        }

        let mut res: Vec<(u32, f32)> = heap.into_iter().map(|s| (s.doc_id, s.score)).collect();
        res.sort_by(|a, b| b.1.total_cmp(&a.1));
        res
    }
}
