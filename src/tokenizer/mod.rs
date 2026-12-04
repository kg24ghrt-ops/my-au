//! Byte-level BPE tokenizer for English and Burmese.
//!
//! Operates on raw UTF-8 bytes so Burmese combining characters and all Unicode
//! are preserved natively. Every byte value is its own token, guaranteeing
//! perfect round trips; merge tokens encode common byte pairs for efficiency.

use std::collections::HashMap;

/// Target vocabulary size (byte tokens + merges + specials).
const VOCAB_TARGET: usize = 1024;

/// Token ids.
pub type TokenId = u32;

/// A trained byte-level BPE tokenizer.
pub struct Tokenizer {
    /// token id -> byte sequence (expansion for decoding).
    vocab: Vec<Vec<u8>>,
    /// byte sequence -> token id (for encoding lookups).
    token_to_id: HashMap<Vec<u8>, TokenId>,
    /// single-byte token lookup: byte -> id.
    byte_id_table: [TokenId; 256],
    /// byte pair -> merge rank (lower = applied first).
    merge_ranks: HashMap<(u8, u8), usize>,
    /// special token ids.
    pub pad_id: TokenId,
    pub unk_id: TokenId,
    pub bos_id: TokenId,
    pub eos_id: TokenId,
}

impl Tokenizer {
    pub fn new() -> Self {
        let mut vocab: Vec<Vec<u8>> = Vec::with_capacity(VOCAB_TARGET);
        let mut token_to_id: HashMap<Vec<u8>, TokenId> = HashMap::new();
        let mut byte_id_table = [0u32; 256];

        let mut push = |b: &[u8]| -> TokenId {
            let id = vocab.len() as TokenId;
            vocab.push(b.to_vec());
            token_to_id.insert(b.to_vec(), id);
            id
        };

        // Special tokens.
        let pad_id = push(b"[PAD]");
        let unk_id = push(b"[UNK]");
        let bos_id = push(b"[BOS]");
        let eos_id = push(b"[EOS]");

        // All 256 byte values -> guaranteed round trip.
        for byte in 0u8..=255 {
            let id = push(&[byte]);
            byte_id_table[byte as usize] = id;
        }

        // Deterministic seed corpus (English + Burmese) to learn common merges.
        let seed: &[&str] = &[
            "the ", " and ", " to ", " of ", " in ", " is ", " it ", " you ",
            " that ", " for ", " with ", " as ", " was ", " on ", " are ",
            "\n", " ", "a ", "i ", "s ", "t ", "e ", "o ", "n ", "r ",
            "\u{1000}\u{100a}\u{1014}\u{102d}", // Burmese: Myanmar
            "\u{102c}\u{102d}\u{102c}", // Burmese vowel signs
            "\u{1015}\u{102d}", // Burmese consonant
            "\u{1004}\u{102d}", "\u{102d}", " Myanmar ", " English ",
            "hello world\n", "good morning\n",
        ];

        let merge_ranks = learn_merges(&seed, VOCAB_TARGET - vocab.len());
        let mut vocab2 = vocab;
        let mut token_to_id2 = token_to_id;
        for ((b1, b2), _rank) in &merge_ranks {
            let pair = vec![*b1, *b2];
            if token_to_id2.contains_key(&pair) {
                continue;
            }
            let id = vocab2.len() as TokenId;
            if id >= VOCAB_TARGET as TokenId {
                break;
            }
            vocab2.push(pair.clone());
            token_to_id2.insert(pair, id);
        }

        Self {
            vocab: vocab2,
            token_to_id: token_to_id2,
            byte_id_table,
            merge_ranks,
            pad_id, unk_id, bos_id, eos_id,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn encode(&self, text: &str) -> Vec<TokenId> {
        let bytes = text.as_bytes();
        if bytes.is_empty() {
            return Vec::new();
        }
        // Start with one token per byte.
        let mut tokens: Vec<TokenId> = bytes.iter().map(|&b| self.byte_id(b)).collect();

        // Greedy BPE: repeatedly merge the adjacent pair with the lowest rank.
        loop {
            let mut best_rank = usize::MAX;
            let mut best_pos = None;
            for i in 0..tokens.len().saturating_sub(1) {
                let b1 = self.token_bytes(tokens[i]);
                let b2 = self.token_bytes(tokens[i + 1]);
                if b1.len() != 1 || b2.len() != 1 {
                    continue;
                }
                let key = (b1[0], b2[0]);
                if let Some(&rank) = self.merge_ranks.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pos = Some(i);
                    }
                }
            }
            match best_pos {
                None => break,
                Some(pos) => {
                    let b1 = self.token_bytes(tokens[pos]);
                    let b2 = self.token_bytes(tokens[pos + 1]);
                    let merged = [b1[0], b2[0]];
                    let merged_id = self
                        .token_to_id
                        .get(&merged.to_vec())
                        .copied()
                        .unwrap_or(self.unk_id);
                    tokens[pos] = merged_id;
                    tokens.remove(pos + 1);
                }
            }
        }
        tokens
    }

    pub fn decode(&self, tokens: &[TokenId]) -> String {
        let mut out = Vec::new();
        for &id in tokens {
            if let Some(bytes) = self.vocab.get(id as usize) {
                out.extend_from_slice(bytes);
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    pub fn decode_lossy(&self, tokens: &[TokenId]) -> String {
        self.decode(tokens)
    }

    fn byte_id(&self, b: u8) -> TokenId {
        self.byte_id_table[b as usize]
    }

    fn token_bytes(&self, id: TokenId) -> &[u8] {
        self.vocab
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }
}

fn learn_merges(seed: &[&str], max_merges: usize) -> HashMap<(u8, u8), usize> {
    let mut pair_counts: HashMap<(u8, u8), usize> = HashMap::new();
    for s in seed {
        let w = s.as_bytes();
        for i in 0..w.len().saturating_sub(1) {
            *pair_counts.entry((w[i], w[i + 1])).or_insert(0) += 1;
        }
    }
    let mut pairs: Vec<((u8, u8), usize)> = pair_counts.into_iter().collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1));
    pairs
        .into_iter()
        .take(max_merges)
        .enumerate()
        .map(|(rank, ((b1, b2), _))| ((b1, b2), rank))
        .collect()
}

impl Default for Tokenizer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_size_reasonable() {
        let t = Tokenizer::new();
        assert!(t.vocab_size() <= VOCAB_TARGET);
        assert!(t.vocab_size() > 256);
    }

    #[test]
    fn round_trip_english() {
        let t = Tokenizer::new();
        let text = "Hello, world! 123\nNewlines and punctuation.";
        let ids = t.encode(text);
        let back = t.decode(&ids);
        assert_eq!(back, text);
    }

    #[test]
    fn round_trip_burmese() {
        let t = Tokenizer::new();
        let text = "မြန်မာဘာသာ \u{1000}\u{102d}\u{101a}\u{102d}\u{102c} preserving combining chars";
        let ids = t.encode(text);
        let back = t.decode(&ids);
        assert_eq!(back, text);
    }

    #[test]
    fn round_trip_mixed() {
        let t = Tokenizer::new();
        let text = "English \u{1000}\u{1014}\u{102d} Myanmar mixed \u{102c}\u{102d} test 2024";
        let ids = t.encode(text);
        let back = t.decode(&ids);
        assert_eq!(back, text);
    }

    #[test]
    fn round_trip_special_chars() {
        let t = Tokenizer::new();
        for text in [
            "",
            " ",
            "\n",
            "\t",
            "1234567890",
            "!@#$%^&*()",
            "\u{1000}", // rare Burmese
            "\u{103a}", // combining mark
            "\u{e0001}", // rare unicode (may be lossy on decode but round-trips as bytes)
        ] {
            let ids = t.encode(text);
            let back = t.decode(&ids);
            assert_eq!(back, text, "round trip failed for {:?}", text);
        }
    }

    #[test]
    fn encode_deterministic() {
        let t = Tokenizer::new();
        let text = "hello burmese \u{1000}\u{1014} test";
        let a = t.encode(text);
        let b = t.encode(text);
        assert_eq!(a, b);
    }

    #[test]
    fn special_tokens_valid() {
        let t = Tokenizer::new();
        assert!(t.pad_id < t.vocab_size() as TokenId);
        assert!(t.unk_id < t.vocab_size() as TokenId);
        assert_eq!(t.decode(&[t.pad_id]), "[PAD]");
    }

    #[test]
    fn burmese_efficiency_measured() {
        let t = Tokenizer::new();
        let burmese = "မြန်မာဘာသာအသာဝိုင်းစာပေးချικά";
        let ids = t.encode(burmese);
        let bytes = burmese.as_bytes().len();
        eprintln!(
            "[test] Burmese: {} bytes -> {} tokens (ratio {:.2})",
            bytes,
            ids.len(),
            bytes as f64 / ids.len().max(1) as f64
        );
        let english = "Myanmar is a country in Southeast Asia.";
        let ids = t.encode(english);
        let bytes = english.as_bytes().len();
        eprintln!(
            "[test] English: {} bytes -> {} tokens (ratio {:.2})",
            bytes,
            ids.len(),
            bytes as f64 / ids.len().max(1) as f64
        );
    }
}
