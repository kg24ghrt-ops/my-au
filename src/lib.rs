//! PocketMind M1 - ~1M parameter bilingual English-Burmese Transformer for Android ARM64.
//!
//! Architecture: decoder-only Transformer (4 layers, d_model=128, 4 heads, d_ff=512,
//! context=128, vocab=1024, RMSNorm, RoPE, SwiGLU, causal self-attention, tied embeddings).
//!
//! Backends: CPU autodiff tensor engine (training) + optional Vulkan 1.1 compute (validation).

pub mod backend;
pub mod checkpoint;
pub mod config;
pub mod dataset;
pub mod evaluation;
pub mod inference;
pub mod model;
pub mod optimizer;
pub mod tokenizer;
pub mod training;

#[cfg(test)]
mod unit_tests;
