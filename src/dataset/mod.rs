//! Dataset pipeline for PocketMind M1.
//!
//! Loads local UTF-8 text corpora, validates encoding, deduplicates, normalizes,
//! and produces train/validation splits. No automatic downloads; no invented
//! training examples. Synthetic data is used strictly for unit tests.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use unicode_normalization::UnicodeNormalization;

/// Statistics about a loaded dataset.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetStats {
    pub total_documents: usize,
    pub total_bytes: usize,
    pub total_chars: usize,
    pub duplicate_documents_removed: usize,
    pub invalid_utf8_records: usize,
    pub train_documents: usize,
    pub val_documents: usize,
}

/// A single document with provenance information.
#[derive(Clone, Debug)]
pub struct Document {
    pub text: String,
    pub source: PathBuf,
    pub language: Option<String>,
    pub byte_length: usize,
}

/// Configuration for dataset loading and splitting.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetConfig {
    pub train_fraction: f32,
    pub shuffle_seed: u64,
    pub min_document_length: usize,
    pub max_document_length: usize,
    pub deduplicate: bool,
    pub normalize_unicode: bool,
}

impl Default for DatasetConfig {
    fn default() -> Self {
        Self {
            train_fraction: 0.9,
            shuffle_seed: 0x9e3779b97f4a7c15,
            min_document_length: 1,
            max_document_length: usize::MAX,
            deduplicate: true,
            normalize_unicode: true,
        }
    }
}

/// Result of loading a dataset: documents plus statistics.
pub struct DatasetLoadResult {
    pub documents: Vec<Document>,
    pub stats: DatasetStats,
}

/// Dataset loader: reads local UTF-8 text files with validation and deduplication.
pub struct DatasetLoader {
    config: DatasetConfig,
}

impl DatasetLoader {
    pub fn new(config: DatasetConfig) -> Self {
        Self { config }
    }

    /// Load a single text file, validating UTF-8 and normalization.
    pub fn load_file(&self, path: &Path) -> std::io::Result<Document> {
        let bytes = std::fs::read(path)?;
        // Validate UTF-8 strictly.
        let text = String::from_utf8(bytes.clone()).map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("invalid UTF-8 in {}: {}", path.display(), e),
            )
        })?;
        let normalized = if self.config.normalize_unicode {
            text.nfc().collect::<String>()
        } else {
            text
        };
        let language = detect_language(&normalized);
        Ok(Document {
            text: normalized,
            source: path.to_path_buf(),
            language,
            byte_length: bytes.len(),
        })
    }

    /// Load multiple files, deduplicate, filter by length, and return stats.
    pub fn load_directory(&self, dir: &Path) -> std::io::Result<DatasetLoadResult> {
        let mut documents = Vec::new();
        let mut invalid_utf8 = 0usize;
        let mut total_bytes = 0usize;

        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file() && path.extension().is_some_and(|e| e == "txt") {
                match std::fs::read(&path) {
                    Ok(bytes) => {
                        total_bytes += bytes.len();
                        match String::from_utf8(bytes.clone()) {
                            Ok(text) => {
                                let normalized = if self.config.normalize_unicode {
                                    text.nfc().collect::<String>()
                                } else {
                                    text
                                };
                                if normalized.len() >= self.config.min_document_length
                                    && normalized.len() <= self.config.max_document_length
                                {
                                    let language = detect_language(&normalized);
                                    documents.push(Document {
                                        text: normalized,
                                        source: path.clone(),
                                        language,
                                        byte_length: bytes.len(),
                                    });
                                }
                            }
                            Err(_) => {
                                invalid_utf8 += 1;
                            }
                        }
                    }
                    Err(_) => {
                        invalid_utf8 += 1;
                    }
                }
            }
        }

        let before_dedup = documents.len();
        if self.config.deduplicate {
            let mut seen: HashSet<String> = HashSet::new();
            documents.retain(|doc| seen.insert(doc.text.clone()));
        }
        let removed = before_dedup - documents.len();

        let stats = DatasetStats {
            total_documents: documents.len(),
            total_bytes,
            total_chars: documents.iter().map(|d| text_len(&d.text)).sum(),
            duplicate_documents_removed: removed,
            invalid_utf8_records: invalid_utf8,
            train_documents: 0,
            val_documents: 0,
        };

        Ok(DatasetLoadResult { documents, stats })
    }

    /// Split documents into train/validation deterministically (shuffled by seed).
    /// Returns (train_docs, val_docs).
    pub fn split_train_val(&self, mut documents: Vec<Document>) -> (Vec<Document>, Vec<Document>) {
        use rand::rngs::StdRng;
        use rand::seq::SliceRandom;
        use rand::SeedableRng;

        let mut rng = StdRng::seed_from_u64(self.config.shuffle_seed);
        documents.shuffle(&mut rng);

        let val_count =
            ((documents.len() as f32) * (1.0 - self.config.train_fraction)).round() as usize;
        let val_count = val_count.min(documents.len());
        let train_count = documents.len() - val_count;

        let train_docs = documents[..train_count].to_vec();
        let val_docs = documents[train_count..].to_vec();

        (train_docs, val_docs)
    }
}

/// Construct fixed-length sequences from documents for training.
/// Each sequence is `seq_len` tokens; the target is the sequence shifted by one.
pub struct SequenceBuilder {
    pub seq_len: usize,
}

impl SequenceBuilder {
    pub fn new(seq_len: usize) -> Self {
        Self { seq_len }
    }

    /// Build sequences from token IDs. Returns (input_ids, targets) where each
    /// is a flat Vec<f32> of length n_sequences * seq_len.
    /// Sequences that don't fill a full block are dropped (no padding).
    pub fn build(&self, token_ids: &[u32]) -> (Vec<f32>, Vec<f32>) {
        let n_sequences = token_ids.len() / (self.seq_len + 1);
        if n_sequences == 0 {
            return (Vec::new(), Vec::new());
        }
        let mut inputs = Vec::with_capacity(n_sequences * self.seq_len);
        let mut targets = Vec::with_capacity(n_sequences * self.seq_len);
        for s in 0..n_sequences {
            let start = s * (self.seq_len + 1);
            for i in 0..self.seq_len {
                inputs.push(token_ids[start + i] as f32);
                targets.push(token_ids[start + i + 1] as f32);
            }
        }
        (inputs, targets)
    }
}

/// Heuristic language detection based on Unicode script ranges.
fn detect_language(text: &str) -> Option<String> {
    let mut burmese = 0u32;
    let mut latin = 0u32;
    for ch in text.chars() {
        let cp = ch as u32;
        if (0x1000..=0x109F).contains(&cp) {
            burmese += 1;
        } else if (0x0041..=0x007A).contains(&cp) || (0x00C0..=0x00FF).contains(&cp) {
            latin += 1;
        }
    }
    if burmese > latin && burmese > 0 {
        Some("my".to_string())
    } else if latin > 0 {
        Some("en".to_string())
    } else {
        None
    }
}

/// Count Unicode characters (grapheme-ish approximation: count chars).
fn text_len(text: &str) -> usize {
    text.chars().count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dataset_load_file_valid_utf8() {
        let dir = std::env::temp_dir().join("pocketmind_m1_dataset_test");
        std::fs::create_dir_all(&dir).expect("create test dir");
        let path = dir.join("test.txt");
        std::fs::write(&path, "hello world\nburmese \u{1000}\u{1014}\u{102d}")
            .expect("write test file");

        let loader = DatasetLoader::new(DatasetConfig::default());
        let doc = loader.load_file(&path).expect("load file");
        assert_eq!(doc.text, "hello world\nburmese \u{1000}\u{1014}\u{102d}");
        assert_eq!(doc.language, Some("en".to_string())); // Latin chars dominate

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn dataset_load_file_rejects_invalid_utf8() {
        let dir = std::env::temp_dir().join("pocketmind_m1_dataset_test2");
        std::fs::create_dir_all(&dir).expect("create test dir");
        let path = dir.join("bad.txt");
        std::fs::write(&path, b"hello \xff\xfe world").expect("write bad file");

        let loader = DatasetLoader::new(DatasetConfig::default());
        let result = loader.load_file(&path);
        assert!(result.is_err(), "invalid UTF-8 should be rejected");

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn dataset_load_directory_stats() {
        let dir = std::env::temp_dir().join("pocketmind_m1_dataset_test3");
        std::fs::create_dir_all(&dir).expect("create test dir");
        std::fs::write(dir.join("a.txt"), "hello world").expect("write a.txt");
        std::fs::write(dir.join("b.txt"), "goodbye world").expect("write b.txt");
        std::fs::write(dir.join("c.txt"), "hello world").expect("write c.txt (duplicate)");

        let loader = DatasetLoader::new(DatasetConfig::default());
        let result = loader.load_directory(&dir).expect("load directory");
        assert_eq!(
            result.stats.total_documents, 2,
            "duplicate should be removed"
        );
        assert_eq!(result.stats.duplicate_documents_removed, 1);
        assert_eq!(result.stats.invalid_utf8_records, 0);

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn dataset_split_deterministic() {
        let loader = DatasetLoader::new(DatasetConfig::default());
        let mut docs = Vec::new();
        for i in 0..100 {
            docs.push(Document {
                text: format!("doc {}", i),
                source: PathBuf::from("test.txt"),
                language: Some("en".to_string()),
                byte_length: format!("doc {}", i).len(),
            });
        }

        let (train1, val1) = loader.split_train_val(docs.clone());
        let (train2, val2) = loader.split_train_val(docs);

        assert_eq!(train1.len(), train2.len());
        assert_eq!(val1.len(), val2.len());
        assert_eq!(
            train1.iter().map(|d| d.text.as_str()).collect::<Vec<_>>(),
            train2.iter().map(|d| d.text.as_str()).collect::<Vec<_>>(),
            "split should be deterministic"
        );
        // No overlap between train and val
        let train_texts: HashSet<_> = train1.iter().map(|d| d.text.as_str()).collect();
        for doc in &val1 {
            assert!(
                !train_texts.contains(doc.text.as_str()),
                "no train/val leakage"
            );
        }
    }

    #[test]
    fn dataset_sequence_builder() {
        let builder = SequenceBuilder::new(4);
        let token_ids: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
        let (inputs, targets) = builder.build(&token_ids);
        // seq_len+1 = 5, so 9/5 = 1 full sequence
        assert_eq!(inputs.len(), 4);
        assert_eq!(targets.len(), 4);
        assert_eq!(inputs, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(targets, vec![2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn dataset_sequence_builder_insufficient() {
        let builder = SequenceBuilder::new(10);
        let token_ids: Vec<u32> = vec![1, 2, 3];
        let (inputs, targets) = builder.build(&token_ids);
        assert!(inputs.is_empty());
        assert!(targets.is_empty());
    }

    #[test]
    fn dataset_detect_language() {
        assert_eq!(detect_language("hello world"), Some("en".to_string()));
        assert_eq!(
            detect_language("\u{1000}\u{1014}\u{102d}"),
            Some("my".to_string())
        );
        assert_eq!(detect_language("123 !@#"), None);
    }
}
