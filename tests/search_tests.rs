use std::collections::HashSet;
use std::path::PathBuf;

use hybrid_search_engine::bm25::Bm25Index;
use hybrid_search_engine::fusion::{linear_fuse, rrf_fuse};
use hybrid_search_engine::persistence::{load_index, save_index};
use hybrid_search_engine::tokenizer::tokenize;
use hybrid_search_engine::vector::embed::embed_text;
use hybrid_search_engine::vector::exact::ExactVectorIndex;
use hybrid_search_engine::vector::hnsw::HnswIndex;
use hybrid_search_engine::vector::ivf::IvfIndex;

#[test]
fn test_tokenizer_and_bm25_ranking() {
    assert_eq!(tokenize("The cats are running quickly!"), vec!["cat", "runn", "quickly"]);

    let mut idx = Bm25Index::default();
    let d0 = idx.add_document("rust systems programming memory safety");
    let d1 = idx.add_document("rust rust rust borrow checker and memory safety");
    let d2 = idx.add_document("python web flask routing");
    idx.finalize();

    let hits = idx.search("rust borrow checker", 3);
    assert_eq!(hits[0].0, d1);
    assert!(hits.iter().any(|h| h.0 == d0));
    assert!(!hits.iter().any(|h| h.0 == d2));
}

#[test]
fn test_vector_exact_ivf_and_hnsw_recall() {
    let topics = [
        "spacecraft rocket launch mars orbit satellite",
        "stock market earnings inflation interest rates",
        "neural network transformer attention gpu inference",
        "football championship stadium tournament goal",
        "linux kernel namespace cgroup seccomp sandbox",
    ];

    let mut exact = ExactVectorIndex::default();
    let mut hnsw = HnswIndex::new(12, 48);
    for i in 0..300 {
        let text = format!("{} doc {}", topics[i % topics.len()], i);
        let id = exact.add(&embed_text(&text));
        hnsw.insert(id, &exact);
    }
    let ivf = IvfIndex::build(&exact, 16, 6);

    let qv = embed_text("linux kernel seccomp sandbox");
    let truth: HashSet<u32> = exact.search(&qv, 10).into_iter().map(|x| x.0).collect();
    let ivf_hits: HashSet<u32> = ivf.search(&exact, &qv, 6, 10).into_iter().map(|x| x.0).collect();
    let hnsw_hits: HashSet<u32> = hnsw.search(&exact, &qv, 32, 10).into_iter().map(|x| x.0).collect();

    assert!(truth.intersection(&ivf_hits).count() >= 8, "IVF recall too low");
    assert!(truth.intersection(&hnsw_hits).count() >= 8, "HNSW recall too low");
}

#[test]
fn test_hybrid_fusion_and_persistence_roundtrip() {
    let mut bm = Bm25Index::default();
    let mut ex = ExactVectorIndex::default();
    for text in [
        "lsm tree write ahead log crash safety",
        "hybrid bm25 vector search engine",
        "transformer attention kv cache",
    ] {
        bm.add_document(text);
        ex.add(&embed_text(text));
    }
    bm.finalize();

    let bm_hits = bm.search("crash safety", 3);
    let vec_hits = ex.search(&embed_text("wal crash safety"), 3);
    let rrf = rrf_fuse(&bm_hits, &vec_hits, 60.0, 2);
    let lin = linear_fuse(&bm_hits, &vec_hits, 0.5, 2);
    assert_eq!(rrf[0].0, 0);
    assert_eq!(lin[0].0, 0);

    let p = PathBuf::from(format!("/tmp/hybrid-idx-test-{}.bin", std::process::id()));
    save_index(&p, &bm, &ex).unwrap();
    let (bm2, ex2) = load_index(&p).unwrap();
    assert_eq!(bm2.search("crash safety", 2), bm.search("crash safety", 2));
    assert_eq!(ex2.search(&embed_text("wal crash safety"), 2), vec_hits[..2].to_vec());
    let _ = std::fs::remove_file(&p);
}
