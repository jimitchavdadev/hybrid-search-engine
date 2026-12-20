use std::collections::HashSet;
use std::time::Instant;

use crate::bm25::Bm25Index;
use crate::corpus::Document;
use crate::fusion::rrf_fuse;
use crate::vector::embed::embed_text;
use crate::vector::exact::ExactVectorIndex;
use crate::vector::hnsw::HnswIndex;
use crate::vector::ivf::IvfIndex;

fn percentile_us(vals: &[f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = (((p / 100.0) * (s.len() as f64 - 1.0)).round() as usize).min(s.len() - 1);
    s[idx]
}

fn recall_at_k(truth: &[(u32, f32)], approx: &[(u32, f32)], k: usize) -> f64 {
    let tset: HashSet<u32> = truth.iter().take(k).map(|x| x.0).collect();
    if tset.is_empty() {
        return 1.0;
    }
    let hits = approx.iter().take(k).filter(|x| tset.contains(&x.0)).count();
    hits as f64 / tset.len() as f64
}

pub fn run_benchmark(docs: &[Document], num_queries: usize, top_k: usize) {
    let t_idx = Instant::now();
    let mut bm25 = Bm25Index::default();
    let mut exact = ExactVectorIndex::default();
    for doc in docs {
        let full = format!("{} {}", doc.title, doc.body);
        bm25.add_document(&full);
        exact.add(&embed_text(&full));
    }
    bm25.finalize();
    let bm25_exact_ms = t_idx.elapsed().as_secs_f64() * 1000.0;

    let t_ivf = Instant::now();
    let ivf = IvfIndex::build(&exact, 256, 8);
    let ivf_ms = t_ivf.elapsed().as_secs_f64() * 1000.0;

    let hnsw_limit = docs.len().min(20_000);
    let t_hnsw = Instant::now();
    let mut hnsw = HnswIndex::new(12, 40);
    for id in 0..hnsw_limit {
        hnsw.insert(id as u32, &exact);
    }
    let hnsw_ms = t_hnsw.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Indexed {} docs: BM25+Exact={:.1} ms | IVF(256 lists)={:.1} ms | HNSW({} docs)={:.1} ms",
        docs.len(), bm25_exact_ms, ivf_ms, hnsw_limit, hnsw_ms
    );

    let stride = (docs.len() / num_queries.max(1)).max(1);
    let queries: Vec<String> = (0..num_queries.min(docs.len()))
        .map(|i| docs[(i * stride) % docs.len()].title.clone())
        .collect();

    let mut bm25_lat = Vec::with_capacity(queries.len());
    let mut exact_lat = Vec::with_capacity(queries.len());
    let mut ivf_lat = Vec::with_capacity(queries.len());
    let mut hybrid_lat = Vec::with_capacity(queries.len());
    let mut ivf_recalls = Vec::with_capacity(queries.len());

    for q in &queries {
        let qv = embed_text(q);

        let t0 = Instant::now();
        let bm_hits = bm25.search(q, top_k * 3);
        bm25_lat.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = Instant::now();
        let ex_hits = exact.search(&qv, top_k);
        exact_lat.push(t1.elapsed().as_secs_f64() * 1e6);

        let t2 = Instant::now();
        let ivf_hits = ivf.search(&exact, &qv, 32, top_k);
        ivf_lat.push(t2.elapsed().as_secs_f64() * 1e6);
        ivf_recalls.push(recall_at_k(&ex_hits, &ivf_hits, top_k));

        let t3 = Instant::now();
        let _hyb = rrf_fuse(&bm_hits, &ivf_hits, 60.0, top_k);
        hybrid_lat.push(t3.elapsed().as_secs_f64() * 1e6);
    }

    let avg_ivf_recall: f64 = ivf_recalls.iter().sum::<f64>() / ivf_recalls.len().max(1) as f64;
    println!("Benchmark ({} queries, top_k={}):", queries.len(), top_k);
    println!("  BM25          p50={:>7.1} us | p95={:>7.1} us", percentile_us(&bm25_lat, 50.0), percentile_us(&bm25_lat, 95.0));
    println!("  Vector Exact  p50={:>7.1} us | p95={:>7.1} us | Recall@{} = 1.000", percentile_us(&exact_lat, 50.0), percentile_us(&exact_lat, 95.0), top_k);
    println!("  Vector IVF    p50={:>7.1} us | p95={:>7.1} us | Recall@{} = {:.3} (n_probe=32)", percentile_us(&ivf_lat, 50.0), percentile_us(&ivf_lat, 95.0), top_k, avg_ivf_recall);
    println!("  Hybrid (RRF)  p50={:>7.1} us | p95={:>7.1} us (fusion overhead)", percentile_us(&hybrid_lat, 50.0), percentile_us(&hybrid_lat, 95.0));

    let q0 = "oil prices and stock market economy";
    let q0v = embed_text(q0);
    let top = rrf_fuse(&bm25.search(q0, 20), &ivf.search(&exact, &q0v, 32, 20), 60.0, 3);
    println!("Sample Hybrid Query '{}':", q0);
    for (id, score) in top {
        println!("  [doc {} | rrf={:.4}] {}", id, score, docs[id as usize].title);
    }
}
