//! Model and training configuration.

use serde::{Deserialize, Serialize};

/// Transformer architecture configuration. All dimensions configurable.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub max_context: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub rms_norm_eps: f32,
    pub activation: Activation,
    /// Seed for deterministic parameter initialization.
    pub seed: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Activation {
    Gelu,
    Swiglu,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            vocab_size: 1024,
            max_context: 2048,
            num_layers: 4,
            num_heads: 4,
            head_dim: 32,
            hidden_dim: 128,
            ffn_dim: 512,
            rms_norm_eps: 1e-5,
            activation: Activation::Swiglu,
            seed: 0x9e3779b97f4a7c15,
        }
    }
}

impl ModelConfig {
    /// Hidden dimension = num_heads * head_dim.
    pub fn d_model(&self) -> usize {
        self.num_heads * self.head_dim
    }

    /// Validate all configuration values before model construction.
    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0 {
            return Err("vocab_size must be > 0".to_string());
        }
        if self.max_context == 0 {
            return Err("max_context must be > 0".to_string());
        }
        if self.num_layers == 0 {
            return Err("num_layers must be > 0".to_string());
        }
        if self.num_heads == 0 {
            return Err("num_heads must be > 0".to_string());
        }
        if self.head_dim == 0 {
            return Err("head_dim must be > 0".to_string());
        }
        if self.ffn_dim == 0 {
            return Err("ffn_dim must be > 0".to_string());
        }
        let expected_hidden = self.num_heads * self.head_dim;
        if self.hidden_dim != expected_hidden {
            return Err(format!(
                "hidden_dim ({}) must equal num_heads * head_dim ({})",
                self.hidden_dim, expected_hidden
            ));
        }
        if self.rms_norm_eps <= 0.0 {
            return Err("rms_norm_eps must be > 0".to_string());
        }
        Ok(())
    }

    /// Approximate parameter count (tied embeddings, no bias).
    pub fn param_count(&self) -> usize {
        let d = self.d_model();
        let v = self.vocab_size;
        // token embedding (tied with output projection): v * d
        let embed = v * d;
        // per layer:
        // qkv: 3 * d * d ; attn out: d * d
        // rmsnorm attn: d ; rmsnorm ffn: d
        // ffn: swiglu: d * ffn * 2 (gate+up) ; ffn down: ffn * d
        let per_layer = 3 * d * d + d * d + d + d + d * self.ffn_dim * 2 + self.ffn_dim * d;
        embed + self.num_layers * per_layer
    }
}

/// Training hyperparameters.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainConfig {
    pub batch_size: usize,
    pub seq_len: usize,
    pub learning_rate: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub num_epochs: usize,
    pub checkpoint_interval: usize,
    pub cpu_threads: usize,
    pub use_gpu: bool,
}

impl TrainConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.batch_size == 0 {
            return Err("batch_size must be > 0".to_string());
        }
        if self.seq_len == 0 {
            return Err("seq_len must be > 0".to_string());
        }
        if self.learning_rate <= 0.0 {
            return Err("learning_rate must be > 0".to_string());
        }
        if self.weight_decay < 0.0 {
            return Err("weight_decay must be >= 0".to_string());
        }
        if self.grad_clip <= 0.0 {
            return Err("grad_clip must be > 0".to_string());
        }
        if self.cpu_threads == 0 {
            return Err("cpu_threads must be > 0".to_string());
        }
        if self.use_gpu {
            return Err(
                "use_gpu=true is not supported; GPU training is validation-only. Set use_gpu=false."
                    .to_string(),
            );
        }
        Ok(())
    }
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            batch_size: 4,
            seq_len: 128,
            learning_rate: 3e-4,
            weight_decay: 0.01,
            grad_clip: 1.0,
            num_epochs: 1,
            checkpoint_interval: 100,
            cpu_threads: 4,
            use_gpu: false,
        }
    }
}

/// Runtime backend selection.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Default)]
pub enum Backend {
    #[default]
    Cpu,
    Vulkan,
}
