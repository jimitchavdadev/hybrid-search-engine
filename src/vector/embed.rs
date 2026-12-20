use crate::tokenizer::tokenize;

pub const EMBED_DIM: usize = 64;

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn add_feature(vec: &mut [f32; EMBED_DIM], feat: &[u8], weight: f32) {
    let h = fnv1a_64(feat);
    let idx = (h as usize) % EMBED_DIM;
    let sign = if ((h >> 63) & 1) == 1 { -1.0f32 } else { 1.0f32 };
    vec[idx] += sign * weight;
}

pub fn embed_text(text: &str) -> [f32; EMBED_DIM] {
    let mut vec = [0.0f32; EMBED_DIM];
    let tokens = tokenize(text);
    for (i, tok) in tokens.iter().enumerate() {
        add_feature(&mut vec, tok.as_bytes(), 2.0);
        if i + 1 < tokens.len() {
            let bigram = format!("{}_{}", tok, tokens[i + 1]);
            add_feature(&mut vec, bigram.as_bytes(), 1.5);
        }
        let bytes = tok.as_bytes();
        if bytes.len() >= 3 {
            for w in bytes.windows(3) {
                add_feature(&mut vec, w, 0.6);
            }
        }
    }

    let sq: f32 = vec.iter().map(|v| v * v).sum();
    if sq > 0.0 {
        let inv = 1.0f32 / sq.sqrt();
        for v in &mut vec {
            *v *= inv;
        }
    }
    vec
}

#[inline]
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    for (ca, cb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        acc0 += ca[0] * cb[0];
        acc1 += ca[1] * cb[1];
        acc2 += ca[2] * cb[2];
        acc3 += ca[3] * cb[3];
    }
    (acc0 + acc1) + (acc2 + acc3)
}
