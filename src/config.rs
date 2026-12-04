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
            max_context: 128,
            num_layers: 4,
            num_heads: 4,
            head_dim: 32,
            hidden_dim: 128,
            ffn_dim: 512,
            rms_norm_eps: 1e-5,
            activation: Activation::Swiglu,
        }
    }
}

impl ModelConfig {
    /// Hidden dimension = num_heads * head_dim.
    pub fn d_model(&self) -> usize {
        self.num_heads * self.head_dim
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
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Backend {
    Cpu,
    Vulkan,
}

impl Default for Backend {
    fn default() -> Self {
        Backend::Cpu
    }
}
