use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::vector::embed::{dot_product, EMBED_DIM};

#[derive(Copy, Clone, PartialEq)]
struct MinHit {
    doc_id: u32,
    score: f32,
}

impl Eq for MinHit {}

impl Ord for MinHit {
    fn cmp(&self, other: &Self) -> Ordering {
        other.score.total_cmp(&self.score).then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

impl PartialOrd for MinHit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone)]
pub struct ExactVectorIndex {
    pub dim: usize,
    pub data: Vec<f32>,
}

impl Default for ExactVectorIndex {
    fn default() -> Self {
        Self { dim: EMBED_DIM, data: Vec::new() }
    }
}

impl ExactVectorIndex {
    pub fn len(&self) -> usize {
        self.data.len() / self.dim
    }

    pub fn add(&mut self, vec: &[f32]) -> u32 {
        assert_eq!(vec.len(), self.dim);
        let id = self.len() as u32;
        self.data.extend_from_slice(vec);
        id
    }

    #[inline]
    pub fn get(&self, doc_id: u32) -> &[f32] {
        let start = (doc_id as usize) * self.dim;
        &self.data[start..start + self.dim]
    }

    pub fn search(&self, query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
        if top_k == 0 || self.data.is_empty() {
            return Vec::new();
        }
        let mut heap = BinaryHeap::with_capacity(top_k + 1);
        for (idx, vec) in self.data.chunks_exact(self.dim).enumerate() {
            let sim = dot_product(query, vec);
            if heap.len() < top_k {
                heap.push(MinHit { doc_id: idx as u32, score: sim });
            } else if let Some(top) = heap.peek() {
                if sim > top.score {
                    heap.pop();
                    heap.push(MinHit { doc_id: idx as u32, score: sim });
                }
            }
        }
        let mut out: Vec<(u32, f32)> = heap.into_iter().map(|h| (h.doc_id, h.score)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }
}
