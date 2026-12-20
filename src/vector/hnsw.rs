use std::collections::{BinaryHeap, HashSet};
use std::cmp::Ordering;

use crate::vector::embed::dot_product;
use crate::vector::exact::ExactVectorIndex;

#[derive(Copy, Clone, PartialEq)]
struct Cand {
    id: u32,
    sim: f32,
}
impl Eq for Cand {}
impl Ord for Cand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sim.total_cmp(&other.sim).then_with(|| other.id.cmp(&self.id))
    }
}
impl PartialOrd for Cand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub struct HnswIndex {
    pub m: usize,
    pub ef_construction: usize,
    levels: Vec<Vec<Vec<u32>>>, // [node][level] -> neighbors
    entry: Option<(u32, usize)>,
    rng: u64,
}

impl HnswIndex {
    pub fn new(m: usize, ef_construction: usize) -> Self {
        Self {
            m: m.max(4),
            ef_construction: ef_construction.max(m),
            levels: Vec::new(),
            entry: None,
            rng: 0x517c_c1b7_2722_0a95,
        }
    }

    fn random_level(&mut self) -> usize {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        let u = ((self.rng >> 40) as f64 + 1.0) / 16_777_217.0;
        let ml = 1.0 / (self.m as f64).ln();
        ((-u.ln() * ml).floor() as usize).min(6)
    }

    pub fn insert(&mut self, id: u32, store: &ExactVectorIndex) {
        let lvl = self.random_level();
        while self.levels.len() <= id as usize {
            self.levels.push(Vec::new());
        }
        self.levels[id as usize] = vec![Vec::new(); lvl + 1];

        let Some((mut curr, max_lvl)) = self.entry else {
            self.entry = Some((id, lvl));
            return;
        };

        let q = store.get(id);
        let mut curr_sim = dot_product(q, store.get(curr));
        for l in (lvl + 1..=max_lvl).rev() {
            loop {
                let mut improved = false;
                for &nb in &self.levels[curr as usize][l] {
                    let s = dot_product(q, store.get(nb));
                    if s > curr_sim {
                        curr_sim = s;
                        curr = nb;
                        improved = true;
                    }
                }
                if !improved {
                    break;
                }
            }
        }

        let top_l = lvl.min(max_lvl);
        for l in (0..=top_l).rev() {
            let max_nb = if l == 0 { self.m * 2 } else { self.m };
            let cands = self.search_layer(store, q, curr, l, self.ef_construction);
            let chosen: Vec<u32> = cands.iter().take(max_nb).map(|c| c.id).collect();
            self.levels[id as usize][l] = chosen.clone();
            for nb in chosen {
                self.levels[nb as usize][l].push(id);
                if self.levels[nb as usize][l].len() > max_nb {
                    let nb_vec = store.get(nb);
                    self.levels[nb as usize][l].sort_by(|&a, &b| {
                        dot_product(nb_vec, store.get(b)).total_cmp(&dot_product(nb_vec, store.get(a)))
                    });
                    self.levels[nb as usize][l].truncate(max_nb);
                }
            }
            if let Some(first) = cands.first() {
                curr = first.id;
            }
        }
        if lvl > max_lvl {
            self.entry = Some((id, lvl));
        }
    }

    fn search_layer(&self, store: &ExactVectorIndex, q: &[f32], entry: u32, level: usize, ef: usize) -> Vec<Cand> {
        let mut visited = HashSet::with_capacity(ef * 2);
        visited.insert(entry);
        let s0 = dot_product(q, store.get(entry));
        let mut cands = BinaryHeap::new();
        cands.push(Cand { id: entry, sim: s0 });
        let mut results = vec![Cand { id: entry, sim: s0 }];

        while let Some(cur) = cands.pop() {
            let worst = results.last().map(|r| r.sim).unwrap_or(f32::NEG_INFINITY);
            if cur.sim < worst && results.len() >= ef {
                break;
            }
            for &nb in &self.levels[cur.id as usize][level] {
                if !visited.insert(nb) {
                    continue;
                }
                let s = dot_product(q, store.get(nb));
                if results.len() < ef || s > worst {
                    cands.push(Cand { id: nb, sim: s });
                    results.push(Cand { id: nb, sim: s });
                    results.sort_by(|a, b| b.sim.total_cmp(&a.sim));
                    if results.len() > ef {
                        results.truncate(ef);
                    }
                }
            }
        }
        results
    }

    pub fn search(&self, store: &ExactVectorIndex, q: &[f32], ef_search: usize, top_k: usize) -> Vec<(u32, f32)> {
        let Some((mut curr, max_lvl)) = self.entry else {
            return Vec::new();
        };
        let mut curr_sim = dot_product(q, store.get(curr));
        for l in (1..=max_lvl).rev() {
            loop {
                let mut improved = false;
                for &nb in &self.levels[curr as usize][l] {
                    let s = dot_product(q, store.get(nb));
                    if s > curr_sim {
                        curr_sim = s;
                        curr = nb;
                        improved = true;
                    }
                }
                if !improved {
                    break;
                }
            }
        }
        let res = self.search_layer(store, q, curr, 0, ef_search.max(top_k));
        res.into_iter().take(top_k).map(|c| (c.id, c.sim)).collect()
    }
}
