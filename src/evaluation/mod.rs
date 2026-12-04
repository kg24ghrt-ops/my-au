//! Evaluation utilities for PocketMind M1.
//!
//! Provides loss and perplexity metrics. Distinguishes random-initialization
//! evaluation from trained-model evaluation (no claim of useful generation
//! without real training).

use crate::backend::cpu::tensor::TensorHandle;
use crate::model::transformer::Transformer;

/// Compute average cross-entropy loss over evaluation batches.
pub fn eval_loss(
    model: &Transformer,
    batches: &[(&TensorHandle, &TensorHandle)],
    seq_len: usize,
) -> f32 {
    let mut total = 0.0f32;
    for (ids, targets) in batches {
        let mut model_clone = model.clone_params();
        let loss = model_clone.forward_loss(ids, targets, seq_len);
        total += loss;
    }
    total / batches.len() as f32
}

/// Perplexity = exp(loss). Lower is better.
pub fn perplexity(loss: f32) -> f32 {
    loss.exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perplexity_range() {
        assert!((perplexity(0.0) - 1.0).abs() < 1e-6);
        assert!(perplexity(1.0) > 1.0);
        assert!(perplexity(5.0) > perplexity(1.0));
    }
}
