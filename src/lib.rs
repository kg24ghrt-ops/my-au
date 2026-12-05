//! PocketMind M1 - ~1M parameter English Transformer for Android ARM64 (Termux).
//!
//! Architecture: decoder-only Transformer (4 layers, d_model=128, 4 heads, d_ff=512,
//! context=2048, vocab=1024, RMSNorm, RoPE, SwiGLU, causal self-attention, tied embeddings).
//!
//! Backends: CPU autodiff tensor engine (training + inference) + optional Vulkan 1.1 compute (validation).
//!
//! English language understanding only. No safety alignment.
//!
//! Clippy allows: the CPU tensor engine uses index-based access and closure captures
//! that trigger needless_range_loop and redundant_locals. These are inherent to the
//! tensor operation patterns, not bugs.
#![allow(clippy::needless_range_loop)]
#![allow(clippy::redundant_locals)]
#![allow(clippy::manual_div_ceil)]
#![allow(clippy::manual_is_multiple_of)]
#![allow(clippy::needless_as_bytes)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]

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
