use std::collections::HashMap;

pub fn rrf_fuse(
    bm25_hits: &[(u32, f32)],
    vec_hits: &[(u32, f32)],
    rrf_k: f32,
    top_k: usize,
) -> Vec<(u32, f32)> {
    let mut scores: HashMap<u32, f32> = HashMap::new();
    for (rank, &(doc_id, _)) in bm25_hits.iter().enumerate() {
        *scores.entry(doc_id).or_insert(0.0) += 1.0 / (rrf_k + (rank as f32) + 1.0);
    }
    for (rank, &(doc_id, _)) in vec_hits.iter().enumerate() {
        *scores.entry(doc_id).or_insert(0.0) += 1.0 / (rrf_k + (rank as f32) + 1.0);
    }
    let mut out: Vec<(u32, f32)> = scores.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.truncate(top_k);
    out
}

fn min_max_normalize(hits: &[(u32, f32)]) -> HashMap<u32, f32> {
    if hits.is_empty() {
        return HashMap::new();
    }
    let min_s = hits.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
    let max_s = hits.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
    let span = (max_s - min_s).max(1e-6);
    hits.iter()
        .map(|&(id, s)| (id, if (max_s - min_s).abs() < 1e-9 { 1.0 } else { (s - min_s) / span }))
        .collect()
}

pub fn linear_fuse(
    bm25_hits: &[(u32, f32)],
    vec_hits: &[(u32, f32)],
    alpha_vec: f32,
    top_k: usize,
) -> Vec<(u32, f32)> {
    let bm = min_max_normalize(bm25_hits);
    let vc = min_max_normalize(vec_hits);
    let mut combined: HashMap<u32, f32> = HashMap::new();

    for (&id, &s) in &bm {
        *combined.entry(id).or_insert(0.0) += (1.0 - alpha_vec) * s;
    }
    for (&id, &s) in &vc {
        *combined.entry(id).or_insert(0.0) += alpha_vec * s;
    }
    let mut out: Vec<(u32, f32)> = combined.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.truncate(top_k);
    out
}
