use crate::vector::embed::{dot_product, EMBED_DIM};
use crate::vector::exact::ExactVectorIndex;

pub struct IvfIndex {
    pub n_lists: usize,
    pub centroids: Vec<f32>,
    pub lists: Vec<Vec<u32>>,
}

impl IvfIndex {
    pub fn build(store: &ExactVectorIndex, n_lists: usize, iters: usize) -> Self {
        let n_docs = store.len();
        let k = n_lists.min(n_docs).max(1);
        let dim = EMBED_DIM;
        let step = (n_docs / k).max(1);

        let mut centroids = Vec::with_capacity(k * dim);
        for c in 0..k {
            centroids.extend_from_slice(store.get(((c * step) % n_docs) as u32));
        }

        // Train centroids on a deterministic stride sample for fast 100k indexing
        let sample_stride = (n_docs / 8192).max(1);
        for _ in 0..iters {
            let mut sums = vec![0.0f32; k * dim];
            let mut counts = vec![0usize; k];
            let mut doc_id = 0usize;
            while doc_id < n_docs {
                let v = store.get(doc_id as u32);
                let cid = nearest_centroid(v, &centroids, k, dim);
                counts[cid] += 1;
                let dst = &mut sums[cid * dim..(cid + 1) * dim];
                for j in 0..dim {
                    dst[j] += v[j];
                }
                doc_id += sample_stride;
            }
            for cid in 0..k {
                if counts[cid] == 0 {
                    continue;
                }
                let src = &sums[cid * dim..(cid + 1) * dim];
                let sq: f32 = src.iter().map(|x| x * x).sum();
                if sq > 0.0 {
                    let inv = 1.0f32 / sq.sqrt();
                    let dst = &mut centroids[cid * dim..(cid + 1) * dim];
                    for j in 0..dim {
                        dst[j] = src[j] * inv;
                    }
                }
            }
        }

        let mut lists = vec![Vec::new(); k];
        for doc_id in 0..n_docs {
            let cid = nearest_centroid(store.get(doc_id as u32), &centroids, k, dim);
            lists[cid].push(doc_id as u32);
        }

        Self { n_lists: k, centroids, lists }
    }

    pub fn search(
        &self,
        store: &ExactVectorIndex,
        query: &[f32],
        n_probe: usize,
        top_k: usize,
    ) -> Vec<(u32, f32)> {
        if top_k == 0 || self.n_lists == 0 {
            return Vec::new();
        }
        let probe = n_probe.min(self.n_lists).max(1);
        let mut c_scores: Vec<(usize, f32)> = (0..self.n_lists)
            .map(|c| (c, dot_product(query, &self.centroids[c * EMBED_DIM..(c + 1) * EMBED_DIM])))
            .collect();
        c_scores.select_nth_unstable_by(probe - 1, |a, b| b.1.total_cmp(&a.1));

        let mut hits = Vec::with_capacity(probe * 64);
        for &(cid, _) in &c_scores[..probe] {
            for &doc_id in &self.lists[cid] {
                hits.push((doc_id, dot_product(query, store.get(doc_id))));
            }
        }
        if hits.len() > top_k {
            hits.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
            hits.truncate(top_k);
        }
        hits.sort_by(|a, b| b.1.total_cmp(&a.1));
        hits
    }
}

#[inline]
fn nearest_centroid(vec: &[f32], centroids: &[f32], k: usize, dim: usize) -> usize {
    let mut best_c = 0;
    let mut best_sim = f32::NEG_INFINITY;
    for c in 0..k {
        let sim = dot_product(vec, &centroids[c * dim..(c + 1) * dim]);
        if sim > best_sim {
            best_sim = sim;
            best_c = c;
        }
    }
    best_c
}
