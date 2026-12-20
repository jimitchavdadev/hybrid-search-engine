use std::env;
use std::path::PathBuf;
use std::process;

use hybrid_search_engine::bench::run_benchmark;
use hybrid_search_engine::bm25::Bm25Index;
use hybrid_search_engine::corpus::load_ag_news_csv;
use hybrid_search_engine::fusion::rrf_fuse;
use hybrid_search_engine::vector::embed::embed_text;
use hybrid_search_engine::vector::exact::ExactVectorIndex;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "--help" | "-h") {
        println!(
            "Usage:\n  hybrid-search-engine bench --corpus <csv> [--limit 100000] [--queries 100] [--top-k 10]\n  \
             hybrid-search-engine query --corpus <csv> --q <text> [--limit 100000] [--top-k 5]"
        );
        return;
    }

    let mode = args[0].as_str();
    let mut corpus = PathBuf::from("data/ag_news_train.csv");
    let mut limit = 100_000usize;
    let mut queries = 100usize;
    let mut top_k = 10usize;
    let mut query_text = String::from("artificial intelligence chips");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--corpus" => { i += 1; corpus = PathBuf::from(&args[i]); }
            "--limit" => { i += 1; limit = args[i].parse().expect("bad --limit"); }
            "--queries" => { i += 1; queries = args[i].parse().expect("bad --queries"); }
            "--top-k" => { i += 1; top_k = args[i].parse().expect("bad --top-k"); }
            "--q" => { i += 1; query_text = args[i].clone(); }
            other => { eprintln!("unknown arg: {}", other); process::exit(2); }
        }
        i += 1;
    }

    let docs = load_ag_news_csv(&corpus, limit).unwrap_or_else(|e| {
        eprintln!("Corpus load error: {}", e);
        process::exit(1);
    });

    match mode {
        "bench" => run_benchmark(&docs, queries, top_k),
        "query" => {
            let mut bm25 = Bm25Index::default();
            let mut exact = ExactVectorIndex::default();
            for d in &docs {
                let full = format!("{} {}", d.title, d.body);
                bm25.add_document(&full);
                exact.add(&embed_text(&full));
            }
            bm25.finalize();
            let qv = embed_text(&query_text);
            let bm = bm25.search(&query_text, top_k * 3);
            let vc = exact.search(&qv, top_k * 3);
            for (rank, (id, score)) in rrf_fuse(&bm, &vc, 60.0, top_k).into_iter().enumerate() {
                println!("{}. [doc={} score={:.5}] {}", rank + 1, id, score, docs[id as usize].title);
            }
        }
        other => {
            eprintln!("unknown subcommand: {}", other);
            process::exit(2);
        }
    }
}
