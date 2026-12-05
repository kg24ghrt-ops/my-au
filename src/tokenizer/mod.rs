//! Byte-level BPE tokenizer for English.
//!
//! Operates on raw UTF-8 bytes so all Unicode is preserved natively. Every byte
//! value is its own token, guaranteeing perfect round trips; merge tokens encode
//! common byte pairs for efficiency.
//!
//! The BPE merge table maps pairs of token IDs to merge ranks. After merging two
//! tokens into a new token, the new token can participate in further merges,
//! enabling iterative multi-level BPE (e.g. bytes [a,b] -> token "ab", then
//! "ab" + byte [c] -> token "abc").

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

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

        // No merges trained here. Call train_merges_from_texts() on the actual
        // training corpus before using the tokenizer for training/inference.
        Self {
            vocab,
            token_to_id,
            byte_id_table,
            merge_ranks: HashMap::new(),
            pad_id,
            unk_id,
            bos_id,
            eos_id,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Train BPE merge table on the actual training corpus (raw bytes per doc).
    ///
    /// Iterative BPE: start from one byte-token per byte, repeatedly merge the
    /// most frequent adjacent pair across all documents, assign it a new token
    /// id, and rewrite all sequences. Stops when `max_merges` merges are learned
    /// or the vocab reaches `VOCAB_TARGET`. After this returns, the tokenizer is
    /// "frozen" — do not call this again before training/inference.
    pub fn train_merges_from_texts(&mut self, texts: &[Vec<u8>], max_merges: usize) {
        if !self.merge_ranks.is_empty() {
            // Already trained; do not double-train.
            return;
        }
        let merges_to_learn = max_merges.min(VOCAB_TARGET.saturating_sub(self.vocab.len()));
        if merges_to_learn == 0 {
            return;
        }

        // Initial sequences: one byte-token per byte.
        let mut sequences: Vec<Vec<TokenId>> = texts
            .iter()
            .map(|t| t.iter().map(|&b| self.byte_id_table[b as usize]).collect())
            .collect();

        let mut next_rank = 0usize;
        for _ in 0..merges_to_learn {
            // Count adjacent pairs across all sequences.
            let mut pair_counts: HashMap<(TokenId, TokenId), usize> = HashMap::new();
            for seq in &sequences {
                for i in 0..seq.len().saturating_sub(1) {
                    *pair_counts.entry((seq[i], seq[i + 1])).or_insert(0) += 1;
                }
            }
            if pair_counts.is_empty() {
                break;
            }

            // Most frequent pair; deterministic tie-break by pair id ascending.
            let ((t1, t2), _) = pair_counts
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .expect("pair_counts non-empty");

            // Build merged byte sequence.
            let mut merged = self.vocab[t1 as usize].clone();
            merged.extend_from_slice(&self.vocab[t2 as usize]);
            if self.token_to_id.contains_key(&merged) {
                // Pair already represented; skip to avoid infinite loop.
                continue;
            }

            let new_id = self.vocab.len() as TokenId;
            if new_id >= VOCAB_TARGET as TokenId {
                break;
            }

            self.merge_ranks.insert((t1, t2), next_rank);
            next_rank += 1;
            self.vocab.push(merged.clone());
            self.token_to_id.insert(merged, new_id);

            // Rewrite all sequences: replace (t1, t2) -> new_id left-to-right.
            for seq in &mut sequences {
                let mut i = 0usize;
                while i < seq.len().saturating_sub(1) {
                    if seq[i] == t1 && seq[i + 1] == t2 {
                        seq[i] = new_id;
                        seq.remove(i + 1);
                    } else {
                        i += 1;
                    }
                }
            }
        }
    }

    /// Average tokens per word across the given texts (post-training tokenization).
    pub fn avg_tokens_per_word(&self, texts: &[Vec<u8>]) -> f64 {
        if texts.is_empty() {
            return 0.0;
        }
        let mut total_tokens = 0usize;
        let mut total_words = 0usize;
        for t in texts {
            let ids = self.encode_bytes(t);
            total_tokens += ids.len();
            // Word count = whitespace-delimited runs of non-whitespace.
            let s = std::str::from_utf8(t).unwrap_or("");
            total_words += s.split_whitespace().count().max(1);
        }
        if total_words == 0 {
            return 0.0;
        }
        total_tokens as f64 / total_words as f64
    }

    /// Average bytes per token across the given texts (post-training tokenization).
    pub fn avg_bytes_per_token(&self, texts: &[Vec<u8>]) -> f64 {
        if texts.is_empty() {
            return 0.0;
        }
        let mut total_bytes = 0usize;
        let mut total_tokens = 0usize;
        for t in texts {
            total_bytes += t.len();
            total_tokens += self.encode_bytes(t).len();
        }
        if total_tokens == 0 {
            return 0.0;
        }
        total_bytes as f64 / total_tokens as f64
    }

    /// Encode raw bytes (already BPE-trained) into token IDs.
    fn encode_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        if bytes.is_empty() {
            return Vec::new();
        }
        let mut tokens: Vec<TokenId> = bytes.iter().map(|&b| self.byte_id(b)).collect();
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

    /// Encode text into token IDs using iterative BPE merging.
    pub fn encode(&self, text: &str) -> Vec<TokenId> {
        self.encode_bytes(text.as_bytes())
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
    fn round_trip_english_punctuation() {
        let t = Tokenizer::new();
        let text = "Don't stop believing. (It works.) \"Yes\" — done.";
        let ids = t.encode(text);
        let back = t.decode(&ids);
        assert_eq!(back, text);
    }

    #[test]
    fn round_trip_mixed() {
        let t = Tokenizer::new();
        let text = "English text mixed with numbers 2024 and symbols!@#";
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
        let text = "hello world test";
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
    fn english_efficiency_measured() {
        let mut t = Tokenizer::new();
        let corpus: Vec<Vec<u8>> = vec![
            b"The quick brown fox jumps over the lazy dog.".to_vec(),
            b"Hello world! This is a test of English language understanding.".to_vec(),
            b"To be or not to be, that is the question.".to_vec(),
        ];
        t.train_merges_from_texts(&corpus, 500);
        let english = "The quick brown fox jumps over the lazy dog.";
        let ids = t.encode(english);
        let bytes = english.len();
        eprintln!(
            "[test] English: {} bytes -> {} tokens (ratio {:.2})",
            bytes,
            ids.len(),
            bytes as f64 / ids.len().max(1) as f64
        );
        let back = t.decode(&ids);
        assert_eq!(back, english);
    }

    #[test]
    fn iterative_bpe_merges_longer_tokens() {
        let mut t = Tokenizer::new();
        let corpus: Vec<Vec<u8>> = vec![b"hellohellohello".to_vec()];
        t.train_merges_from_texts(&corpus, 500);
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
    fn train_merges_from_corpus_expands_vocab() {
        let mut t = Tokenizer::new();
        let before = t.vocab_size();
        let corpus: Vec<Vec<u8>> = vec![
            b"the quick brown fox".to_vec(),
            b"the lazy dog jumps".to_vec(),
            b"quick brown fox jumps".to_vec(),
        ];
        t.train_merges_from_texts(&corpus, 100);
        let after = t.vocab_size();
        assert!(
            after > before,
            "vocab should grow from {} to {}",
            before,
            after
        );
        assert!(
            after <= VOCAB_TARGET,
            "vocab should not exceed target {}",
            VOCAB_TARGET
        );
    }

    #[test]
    fn train_merges_respects_vocab_target() {
        let mut t = Tokenizer::new();
        let corpus: Vec<Vec<u8>> = vec![b"ab".to_vec(); 2000];
        t.train_merges_from_texts(&corpus, 100000);
        assert!(t.vocab_size() <= VOCAB_TARGET);
    }

    #[test]
    fn efficiency_stats_computed() {
        let mut t = Tokenizer::new();
        let corpus: Vec<Vec<u8>> = vec![
            b"The quick brown fox jumps over the lazy dog.".to_vec(),
            b"Hello world test sentence here.".to_vec(),
        ];
        t.train_merges_from_texts(&corpus, 200);
        let atw = t.avg_tokens_per_word(&corpus);
        let abpt = t.avg_bytes_per_token(&corpus);
        eprintln!(
            "[test] avg_tokens_per_word={:.2} avg_bytes_per_token={:.2}",
            atw, abpt
        );
        assert!(atw > 0.0);
        assert!(abpt > 0.0);
    }

    #[test]
    fn save_load_consistency() {
        let t = Tokenizer::new();
        let text = "hello world test 2024!";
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
        let text = "deterministic test";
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
