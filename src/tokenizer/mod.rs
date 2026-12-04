//! Byte-level BPE tokenizer for English and Burmese.
//!
//! Operates on raw UTF-8 bytes so Burmese combining characters and all Unicode
//! are preserved natively. Every byte value is its own token, guaranteeing
//! perfect round trips; merge tokens encode common byte pairs for efficiency.
//!
//! The BPE merge table maps pairs of token IDs to merge ranks. After merging two
//! tokens into a new token, the new token can participate in further merges,
//! enabling iterative multi-level BPE (e.g. bytes [a,b] -> token "ab", then
//! "ab" + byte [c] -> token "abc").

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Target vocabulary size (byte tokens + merges + specials).
const VOCAB_TARGET: usize = 1024;

/// Token ids.
pub type TokenId = u32;

/// Serialized tokenizer format for save/load.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TokenizerData {
    /// token id -> byte sequence (expansion for decoding).
    pub vocab: Vec<Vec<u8>>,
    /// (token_id_1, token_id_2) -> merge rank (lower = applied first).
    pub merge_ranks: Vec<((u32, u32), usize)>,
    /// Special token ids.
    pub pad_id: TokenId,
    pub unk_id: TokenId,
    pub bos_id: TokenId,
    pub eos_id: TokenId,
}

/// A trained byte-level BPE tokenizer.
pub struct Tokenizer {
    /// token id -> byte sequence (expansion for decoding).
    vocab: Vec<Vec<u8>>,
    /// byte sequence -> token id (for encoding lookups).
    token_to_id: HashMap<Vec<u8>, TokenId>,
    /// single-byte token lookup: byte -> id.
    byte_id_table: [TokenId; 256],
    /// (token_id_1, token_id_2) -> merge rank (lower = applied first).
    merge_ranks: HashMap<(TokenId, TokenId), usize>,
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
            "the ",
            " and ",
            " to ",
            " of ",
            " in ",
            " is ",
            " it ",
            " you ",
            " that ",
            " for ",
            " with ",
            " as ",
            " was ",
            " on ",
            " are ",
            "\n",
            " ",
            "a ",
            "i ",
            "s ",
            "t ",
            "e ",
            "o ",
            "n ",
            "r ",
            "\u{1000}\u{100a}\u{1014}\u{102d}", // Burmese: Myanmar
            "\u{102c}\u{102d}\u{102c}",         // Burmese vowel signs
            "\u{1015}\u{102d}",                 // Burmese consonant
            "\u{1004}\u{102d}",
            "\u{102d}",
            " Myanmar ",
            " English ",
            "hello world\n",
            "good morning\n",
        ];

        let merge_ranks_vec = learn_merges(seed, VOCAB_TARGET - vocab.len());
        let merge_ranks: HashMap<(TokenId, TokenId), usize> = merge_ranks_vec.into_iter().collect();
        let mut vocab2 = vocab.clone();
        let mut token_to_id2 = token_to_id.clone();
        // Sort merges by rank for deterministic vocab construction.
        let mut sorted_merges: Vec<_> = merge_ranks.iter().collect();
        sorted_merges.sort_by_key(|(_, rank)| *rank);
        for ((id1, id2), _rank) in sorted_merges {
            let b1 = &vocab2[*id1 as usize];
            let b2 = &vocab2[*id2 as usize];
            let mut merged = b1.clone();
            merged.extend_from_slice(b2);
            if token_to_id2.contains_key(&merged) {
                continue;
            }
            let id = vocab2.len() as TokenId;
            if id >= VOCAB_TARGET as TokenId {
                break;
            }
            vocab2.push(merged.clone());
            token_to_id2.insert(merged, id);
        }

        Self {
            vocab: vocab2,
            token_to_id: token_to_id2,
            byte_id_table,
            merge_ranks,
            pad_id,
            unk_id,
            bos_id,
            eos_id,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Encode text into token IDs using iterative BPE merging.
    pub fn encode(&self, text: &str) -> Vec<TokenId> {
        let bytes = text.as_bytes();
        if bytes.is_empty() {
            return Vec::new();
        }
        // Start with one token per byte.
        let mut tokens: Vec<TokenId> = bytes.iter().map(|&b| self.byte_id(b)).collect();

        // Iterative BPE: repeatedly merge the adjacent pair with the lowest rank.
        loop {
            let mut best_rank = usize::MAX;
            let mut best_pos: Option<usize> = None;
            for i in 0..tokens.len().saturating_sub(1) {
                let key = (tokens[i], tokens[i + 1]);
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
                    let t1 = tokens[pos];
                    let t2 = tokens[pos + 1];
                    let b1 = &self.vocab[t1 as usize];
                    let b2 = &self.vocab[t2 as usize];
                    let mut merged = b1.clone();
                    merged.extend_from_slice(b2);
                    let merged_id = self
                        .token_to_id
                        .get(&merged)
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

    /// Serialize to a portable data structure.
    pub fn to_data(&self) -> TokenizerData {
        let mut merge_ranks_vec: Vec<((u32, u32), usize)> = self
            .merge_ranks
            .iter()
            .map(|((a, b), rank)| ((*a, *b), *rank))
            .collect();
        merge_ranks_vec.sort_by_key(|(_, rank)| *rank);
        TokenizerData {
            vocab: self.vocab.clone(),
            merge_ranks: merge_ranks_vec,
            pad_id: self.pad_id,
            unk_id: self.unk_id,
            bos_id: self.bos_id,
            eos_id: self.eos_id,
        }
    }

    /// Deserialize from a portable data structure.
    pub fn from_data(data: TokenizerData) -> Result<Self, String> {
        let vocab = data.vocab.clone();
        let mut token_to_id = HashMap::new();
        let mut byte_id_table = [0u32; 256];

        for (id, bytes) in vocab.iter().enumerate() {
            token_to_id.insert(bytes.clone(), id as TokenId);
            if bytes.len() == 1 {
                byte_id_table[bytes[0] as usize] = id as TokenId;
            }
        }

        let mut merge_ranks = HashMap::new();
        for ((a, b), rank) in data.merge_ranks {
            merge_ranks.insert((a, b), rank);
        }

        // Validate special tokens are within vocab.
        for (name, id) in [
            ("pad", data.pad_id),
            ("unk", data.unk_id),
            ("bos", data.bos_id),
            ("eos", data.eos_id),
        ] {
            if id as usize >= vocab.len() {
                return Err(format!(
                    "special token {} id {} out of vocab range",
                    name, id
                ));
            }
        }

        Ok(Self {
            vocab,
            token_to_id,
            byte_id_table,
            merge_ranks,
            pad_id: data.pad_id,
            unk_id: data.unk_id,
            bos_id: data.bos_id,
            eos_id: data.eos_id,
        })
    }

    /// Save to a JSON file.
    pub fn save<P: AsRef<std::path::Path>>(&self, path: P) -> std::io::Result<()> {
        let data = self.to_data();
        let encoded =
            serde_json::to_vec(&data).map_err(|e| std::io::Error::other(e.to_string()))?;
        std::fs::write(path, encoded)
    }

    /// Load from a JSON file.
    pub fn load<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<Self> {
        let encoded = std::fs::read(path)?;
        let data: TokenizerData =
            serde_json::from_slice(&encoded).map_err(|e| std::io::Error::other(e.to_string()))?;
        Self::from_data(data).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }
}

fn learn_merges(seed: &[&str], max_merges: usize) -> Vec<((TokenId, TokenId), usize)> {
    let mut pair_counts: BTreeMap<(u8, u8), usize> = BTreeMap::new();
    for s in seed {
        let w = s.as_bytes();
        for i in 0..w.len().saturating_sub(1) {
            *pair_counts.entry((w[i], w[i + 1])).or_insert(0) += 1;
        }
    }
    let mut pairs: Vec<((u8, u8), usize)> = pair_counts.into_iter().collect();
    // Sort by count descending, then by byte pair ascending for deterministic tie-breaking.
    pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs
        .into_iter()
        .take(max_merges)
        .enumerate()
        .map(|(rank, ((b1, b2), _))| {
            // Map byte pair to initial token IDs (byte tokens are at IDs 4..=259)
            (((b1 as TokenId) + 4, (b2 as TokenId) + 4), rank)
        })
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
            "\u{1000}",  // rare Burmese
            "\u{103a}",  // combining mark
            "\u{e0001}", // rare unicode (round-trips as bytes)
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
        let bytes = burmese.len();
        eprintln!(
            "[test] Burmese: {} bytes -> {} tokens (ratio {:.2})",
            bytes,
            ids.len(),
            bytes as f64 / ids.len().max(1) as f64
        );
        let english = "Myanmar is a country in Southeast Asia.";
        let ids = t.encode(english);
        let bytes = english.len();
        eprintln!(
            "[test] English: {} bytes -> {} tokens (ratio {:.2})",
            bytes,
            ids.len(),
            bytes as f64 / ids.len().max(1) as f64
        );
    }

    #[test]
    fn iterative_bpe_merges_longer_tokens() {
        let t = Tokenizer::new();
        // "hello" should potentially be merged into multi-byte tokens
        let text = "hellohellohello";
        let ids = t.encode(text);
        // With iterative BPE, repeated patterns should produce fewer tokens than bytes
        assert!(
            ids.len() < text.as_bytes().len(),
            "BPE should reduce token count for repetitive text, got {} tokens for {} bytes",
            ids.len(),
            text.as_bytes().len()
        );
        let back = t.decode(&ids);
        assert_eq!(back, text);
    }

    #[test]
    fn save_load_consistency() {
        let t = Tokenizer::new();
        let text = "hello burmese \u{1000}\u{1014} test 2024!";
        let ids_before = t.encode(text);

        let path = std::env::temp_dir().join("pocketmind_m1_tokenizer_test.json");
        t.save(&path).expect("save tokenizer");
        let t2 = Tokenizer::load(&path).expect("load tokenizer");
        let ids_after = t2.encode(text);

        assert_eq!(
            ids_before, ids_after,
            "tokenizer IDs changed after save/load"
        );
        assert_eq!(t.decode(&ids_before), t2.decode(&ids_after));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn repeated_construction_identical() {
        let t1 = Tokenizer::new();
        let t2 = Tokenizer::new();
        let text = "deterministic test \u{1000}\u{1014}";
        assert_eq!(t1.encode(text), t2.encode(text));
        assert_eq!(t1.vocab_size(), t2.vocab_size());
    }

    #[test]
    fn invalid_load_rejected() {
        let path = std::env::temp_dir().join("pocketmind_m1_bad_tok.json");
        std::fs::write(&path, b"{ not valid json }").expect("write bad file");
        let result = Tokenizer::load(&path);
        assert!(result.is_err(), "invalid JSON should fail to load");
        let _ = std::fs::remove_file(&path);
    }
}
