//! Inference / generation for PocketMind M1.
//!
//! Implements autoregressive next-token generation with greedy decoding.
//! Output from a randomly initialized model is NOT meaningful language;
//! it is only verified to be deterministic and structurally correct.

use crate::backend::cpu::tensor::{self, TensorHandle};
use crate::model::params::ParamList;
use crate::model::transformer::Transformer;
use crate::tokenizer::Tokenizer;

/// Result of text generation.
pub struct GenerationResult {
    /// Generated token IDs (including the input prefix).
    pub token_ids: Vec<u32>,
    /// Decoded text.
    pub text: String,
}

pub struct Inference {
    tokenizer: Tokenizer,
}

impl Inference {
    pub fn new(tokenizer: Tokenizer) -> Self {
        Self { tokenizer }
    }

    /// Greedy autoregressive generation.
    ///
    /// `prompt_tokens` are the starting token IDs. Generates up to `max_new_tokens`
    /// additional tokens, respecting `config.max_context` as the total limit.
    pub fn generate(
        &self,
        model: &Transformer,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
    ) -> GenerationResult {
        let max_context = model.config.max_context;
        let vocab_size = model.config.vocab_size;
        let max_total = prompt_tokens.len().min(max_context);
        let mut tokens: Vec<u32> = prompt_tokens
            .iter()
            .take(max_total)
            .map(|&t| t % (vocab_size as u32))
            .collect();

        for _ in 0..max_new_tokens {
            if tokens.len() >= max_context {
                break;
            }
            let seq_len = tokens.len();
            let ids = tensor::Tensor::new(
                tokens.iter().map(|&t| t as f32).collect(),
                vec![seq_len],
                false,
            );
            let logits = model.logits_last(&ids, seq_len);
            let last_logits = &logits.data;
            // Argmax over the last position's logits
            let best = (0..vocab_size)
                .min_by(|a, b| {
                    last_logits[*a]
                        .partial_cmp(&last_logits[*b])
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap_or(0) as u32;
            tokens.push(best);
        }

        let text = self.tokenizer.decode(&tokens);
        GenerationResult {
            token_ids: tokens,
            text,
        }
    }

    /// Generate from a text prompt using the tokenizer.
    pub fn generate_text(
        &self,
        model: &Transformer,
        prompt: &str,
        max_new_tokens: usize,
    ) -> GenerationResult {
        let prompt_tokens = self.tokenizer.encode(prompt);
        self.generate(model, &prompt_tokens, max_new_tokens)
    }
}

/// Compute cross-entropy loss over a set of batches (evaluation only, no backward).
pub fn eval_loss(
    model: &Transformer,
    batches: &[(&TensorHandle, &TensorHandle)],
    seq_len: usize,
) -> f32 {
    let mut total = 0.0f32;
    for (ids, targets) in batches {
        // Build a mutable copy of the model for forward_loss (which takes &mut self).
        // Since forward_loss writes gradients, we clone params to avoid mutating.
        let mut model_clone = model.clone_params();
        let loss = model_clone.forward_loss(ids, targets, seq_len);
        total += loss;
    }
    total / batches.len() as f32
}

/// Perplexity = exp(loss).
pub fn perplexity(loss: f32) -> f32 {
    loss.exp()
}

impl Transformer {
    /// Clone parameters for evaluation without consuming the original.
    pub fn clone_params(&self) -> Self {
        let mut params = ParamList::new();
        for p in &self.params.params {
            params.params.push(crate::model::params::Param::new(
                p.data.clone(),
                p.shape.clone(),
                p.requires_grad,
            ));
        }
        Self {
            params,
            blocks: self.blocks.clone(),
            config: self.config.clone(),
            cos: self.cos.clone(),
            sin: self.sin.clone(),
            neg_inf: self.neg_inf,
            embed_idx: self.embed_idx,
            norm_g_idx: self.norm_g_idx,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::tensor::{self};
    use crate::config::{ModelConfig, TrainConfig};
    use crate::training::train::TrainState;

    #[test]
    fn greedy_generation_deterministic() {
        let cfg = ModelConfig {
            vocab_size: 16,
            max_context: 64,
            num_layers: 1,
            num_heads: 2,
            head_dim: 8,
            hidden_dim: 16,
            ffn_dim: 32,
            rms_norm_eps: 1e-5,
            activation: crate::config::Activation::Swiglu,
            seed: 42,
        };
        let tokenizer = Tokenizer::new();
        let inference = Inference::new(tokenizer);
        let model = Transformer::new(&cfg);

        let result1 = inference.generate(&model, &[1, 2, 3], 5);
        let result2 = inference.generate(&model, &[1, 2, 3], 5);
        assert_eq!(
            result1.token_ids, result2.token_ids,
            "generation should be deterministic"
        );
        assert_eq!(result1.text, result2.text);
    }

    #[test]
    fn greedy_generation_respects_context_limit() {
        let cfg = ModelConfig {
            vocab_size: 16,
            max_context: 10,
            num_layers: 1,
            num_heads: 2,
            head_dim: 8,
            hidden_dim: 16,
            ffn_dim: 32,
            rms_norm_eps: 1e-5,
            activation: crate::config::Activation::Swiglu,
            seed: 42,
        };
        let tokenizer = Tokenizer::new();
        let inference = Inference::new(tokenizer);
        let model = Transformer::new(&cfg);

        // Prompt of 8 tokens, try to generate 10 more -> limited to 10 total
        let result = inference.generate(&model, &[1, 2, 3, 4, 5, 6, 7, 8], 10);
        assert!(
            result.token_ids.len() <= 10,
            "should not exceed max_context"
        );
    }

    #[test]
    fn greedy_generation_text_round_trip() {
        let cfg = ModelConfig {
            vocab_size: 16,
            max_context: 64,
            num_layers: 1,
            num_heads: 2,
            head_dim: 8,
            hidden_dim: 16,
            ffn_dim: 32,
            rms_norm_eps: 1e-5,
            activation: crate::config::Activation::Swiglu,
            seed: 42,
        };
        let tokenizer = Tokenizer::new();
        let inference = Inference::new(tokenizer);
        let model = Transformer::new(&cfg);

        let result = inference.generate_text(&model, "hi", 3);
        // Decoding the token IDs should reproduce the text
        let re_decoded = inference.tokenizer.decode(&result.token_ids);
        assert_eq!(result.text, re_decoded);
    }

    #[test]
    fn perplexity_calculation() {
        let loss = std::f32::consts::LN_10;
        let ppl = perplexity(loss);
        assert!(
            (ppl - 10.0).abs() < 1e-4,
            "perplexity of ln(10) should be 10"
        );
    }

    #[test]
    fn eval_loss_smoke() {
        let cfg = ModelConfig {
            vocab_size: 8,
            max_context: 8,
            num_layers: 1,
            num_heads: 2,
            head_dim: 4,
            hidden_dim: 8,
            ffn_dim: 16,
            rms_norm_eps: 1e-5,
            activation: crate::config::Activation::Swiglu,
            seed: 0x9e3779b97f4a7c15,
        };
        let train_cfg = TrainConfig {
            batch_size: 2,
            seq_len: 4,
            learning_rate: 0.01,
            weight_decay: 0.0,
            grad_clip: 1.0,
            num_epochs: 1,
            checkpoint_interval: 10,
            cpu_threads: 2,
            use_gpu: false,
        };
        let state = TrainState::new(&cfg, &train_cfg);
        let seq = 4;
        let b = 2;
        let vocab = 8;
        let mut ids_data = Vec::new();
        let mut tgt_data = Vec::new();
        for i in 0..(b * seq) {
            ids_data.push((i % vocab) as f32);
            tgt_data.push(((i + 1) % vocab) as f32);
        }
        let ids = tensor::Tensor::new(ids_data, vec![b * seq], false);
        let targets = tensor::Tensor::new(tgt_data, vec![b * seq], false);
        let batches = vec![(&ids, &targets)];
        let loss = eval_loss(&state.model, &batches, seq);
        assert!(loss.is_finite(), "eval loss should be finite");
        assert!(loss > 0.0, "loss should be positive");
    }
}
