const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "to", "was", "were", "will", "with",
];

fn normalize_token(tok: &str) -> String {
    if tok.len() > 4 && tok.ends_with("ing") {
        return tok[..tok.len() - 3].to_string();
    }
    if tok.len() > 3 && tok.ends_with("ed") {
        return tok[..tok.len() - 2].to_string();
    }
    if tok.len() > 3 && tok.ends_with('s') && !tok.ends_with("ss") {
        return tok[..tok.len() - 1].to_string();
    }
    tok.to_string()
}

pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            if cur.len() > 1 && !STOPWORDS.contains(&cur.as_str()) {
                tokens.push(normalize_token(&cur));
            }
            cur.clear();
        }
    }
    if !cur.is_empty() && cur.len() > 1 && !STOPWORDS.contains(&cur.as_str()) {
        tokens.push(normalize_token(&cur));
    }
    tokens
}
