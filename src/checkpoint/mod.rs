//! Checkpoint save / load with full optimizer state for resumable training.

use crate::config::{ModelConfig, TrainConfig};
use crate::model::params::ParamList;
use crate::optimizer::AdamWState;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A complete, resumable training checkpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Checkpoint {
    /// Model architecture configuration.
    pub config: ModelConfig,
    /// Training hyperparameters.
    pub train_config: TrainConfig,
    /// Global training step counter.
    pub step: usize,
    /// Parameter data and shapes (in ParamList order).
    pub params: Vec<(Vec<usize>, Vec<f32>)>,
    /// AdamW optimizer state (moments, step counter, hyperparameters).
    pub optimizer: AdamWState,
    /// Deterministic RNG seed used for initialization.
    pub seed: u64,
}

impl Checkpoint {
    /// Create a checkpoint from the current training state.
    pub fn from_training(
        model_params: &ParamList,
        optim: &crate::optimizer::AdamW,
        config: &ModelConfig,
        train_config: &TrainConfig,
        step: usize,
    ) -> Self {
        let params_data = model_params
            .params
            .iter()
            .map(|p| (p.shape.clone(), p.data.clone()))
            .collect();
        Self {
            config: config.clone(),
            train_config: train_config.clone(),
            step,
            params: params_data,
            optimizer: optim.state(),
            seed: config.seed,
        }
    }

    /// Validate compatibility and apply parameter data to a ParamList.
    /// Returns an error on shape or count mismatch instead of panicking.
    pub fn apply_to_params(&self, params: &mut ParamList) -> Result<(), String> {
        if params.params.len() != self.params.len() {
            return Err(format!(
                "checkpoint param count mismatch: model has {}, checkpoint has {}",
                params.params.len(),
                self.params.len()
            ));
        }
        for (i, (p, (shape, data))) in params.params.iter_mut().zip(self.params.iter()).enumerate()
        {
            if &p.shape != shape {
                return Err(format!(
                    "checkpoint shape mismatch at param {}: model {:?} vs checkpoint {:?}",
                    i, p.shape, shape
                ));
            }
            if data.len() != p.numel() {
                return Err(format!(
                    "checkpoint data length mismatch at param {}: model has {}, checkpoint has {}",
                    i,
                    p.numel(),
                    data.len()
                ));
            }
            p.data.clone_from(data);
            p.grad = None;
        }
        Ok(())
    }

    /// Restore optimizer state into an AdamW instance.
    pub fn restore_optimizer(&self, optim: &mut crate::optimizer::AdamW) -> Result<(), String> {
        optim.load_state(self.optimizer.clone())
    }

    /// Save to a JSON file.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let encoded = serde_json::to_vec(self).map_err(|e| std::io::Error::other(e.to_string()))?;
        std::fs::write(path, encoded)
    }

    /// Load from a JSON file, validating the contents.
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let encoded = std::fs::read(path)?;
        let ckpt: Checkpoint = serde_json::from_slice(&encoded)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        // Validate that the embedded config is self-consistent.
        ckpt.config.validate().map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("invalid config: {}", e),
            )
        })?;
        Ok(ckpt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::params::ParamList;

    #[test]
    fn checkpoint_save_load_roundtrip() {
        let mut params = ParamList::new();
        params.params.push(crate::model::params::Param::new(
            vec![1.0f32, 2.0, 3.0],
            vec![3],
            true,
        ));
        params.params.push(crate::model::params::Param::new(
            vec![0.5f32, -1.0],
            vec![2],
            true,
        ));

        let config = ModelConfig {
            vocab_size: 8,
            max_context: 8,
            num_layers: 1,
            num_heads: 2,
            head_dim: 4,
            hidden_dim: 8,
            ffn_dim: 16,
            rms_norm_eps: 1e-5,
            activation: crate::config::Activation::Swiglu,
            seed: 42,
        };
        let train_config = TrainConfig::default();
        let optim = crate::optimizer::AdamW::new(0.001, 0.01, 1.0);

        let ckpt = Checkpoint::from_training(&params, &optim, &config, &train_config, 123);

        let path = std::env::temp_dir().join("pocketmind_m1_ckpt_test.json");
        ckpt.save(&path).expect("save ckpt");
        let loaded = Checkpoint::load(&path).expect("load ckpt");

        assert_eq!(loaded.step, 123);
        assert_eq!(loaded.config.seed, 42);
        assert_eq!(loaded.params.len(), 2);

        // Apply to a fresh ParamList
        let mut params2 = ParamList::new();
        params2.params.push(crate::model::params::Param::new(
            vec![0.0f32; 3],
            vec![3],
            true,
        ));
        params2.params.push(crate::model::params::Param::new(
            vec![0.0f32; 2],
            vec![2],
            true,
        ));
        loaded.apply_to_params(&mut params2).expect("apply params");
        assert_eq!(params2.params[0].data, vec![1.0f32, 2.0, 3.0]);
        assert_eq!(params2.params[1].data, vec![0.5f32, -1.0]);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn checkpoint_rejects_invalid_shape() {
        let mut params = ParamList::new();
        params.params.push(crate::model::params::Param::new(
            vec![1.0f32, 2.0, 3.0],
            vec![3],
            true,
        ));

        let config = ModelConfig {
            vocab_size: 8,
            max_context: 8,
            num_layers: 1,
            num_heads: 2,
            head_dim: 4,
            hidden_dim: 8,
            ffn_dim: 16,
            rms_norm_eps: 1e-5,
            activation: crate::config::Activation::Swiglu,
            seed: 42,
        };
        let train_config = TrainConfig::default();
        let optim = crate::optimizer::AdamW::new(0.001, 0.01, 1.0);

        let ckpt = Checkpoint::from_training(&params, &optim, &config, &train_config, 0);

        // Try to apply to a ParamList with different shape
        let mut params2 = ParamList::new();
        params2.params.push(crate::model::params::Param::new(
            vec![0.0f32; 5],
            vec![5],
            true,
        ));
        let result = ckpt.apply_to_params(&mut params2);
        assert!(result.is_err(), "shape mismatch should fail");
    }

    #[test]
    fn checkpoint_rejects_wrong_count() {
        let mut params = ParamList::new();
        params.params.push(crate::model::params::Param::new(
            vec![1.0f32],
            vec![1],
            true,
        ));

        let config = ModelConfig {
            vocab_size: 8,
            max_context: 8,
            num_layers: 1,
            num_heads: 2,
            head_dim: 4,
            hidden_dim: 8,
            ffn_dim: 16,
            rms_norm_eps: 1e-5,
            activation: crate::config::Activation::Swiglu,
            seed: 42,
        };
        let train_config = TrainConfig::default();
        let optim = crate::optimizer::AdamW::new(0.001, 0.01, 1.0);

        let ckpt = Checkpoint::from_training(&params, &optim, &config, &train_config, 0);

        let mut params2 = ParamList::new();
        // 2 params instead of 1
        params2.params.push(crate::model::params::Param::new(
            vec![0.0f32],
            vec![1],
            true,
        ));
        params2.params.push(crate::model::params::Param::new(
            vec![0.0f32],
            vec![1],
            true,
        ));
        let result = ckpt.apply_to_params(&mut params2);
        assert!(result.is_err(), "count mismatch should fail");
    }

    #[test]
    fn checkpoint_rejects_corrupted_file() {
        let path = std::env::temp_dir().join("pocketmind_m1_bad_ckpt.json");
        std::fs::write(&path, b"{ not valid json }").expect("write bad file");
        let result = Checkpoint::load(&path);
        assert!(result.is_err(), "corrupted file should fail to load");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn checkpoint_optimizer_state_restoration() {
        let mut params = ParamList::new();
        params.params.push(crate::model::params::Param::new(
            vec![1.0f32, 2.0],
            vec![2],
            true,
        ));

        let config = ModelConfig {
            vocab_size: 8,
            max_context: 8,
            num_layers: 1,
            num_heads: 2,
            head_dim: 4,
            hidden_dim: 8,
            ffn_dim: 16,
            rms_norm_eps: 1e-5,
            activation: crate::config::Activation::Swiglu,
            seed: 42,
        };
        let train_config = TrainConfig::default();
        let mut optim = crate::optimizer::AdamW::new(0.001, 0.01, 1.0);
        optim.init(&params);

        // Manually set some optimizer state
        optim.m[0][0] = 0.5;
        optim.v[0][1] = 0.25;
        optim.t = 7;

        let ckpt = Checkpoint::from_training(&params, &optim, &config, &train_config, 10);

        let mut optim2 = crate::optimizer::AdamW::new(0.001, 0.01, 1.0);
        optim2.init(&params);
        ckpt.restore_optimizer(&mut optim2)
            .expect("restore optimizer");

        assert_eq!(optim2.t, 7);
        assert_eq!(optim2.m[0][0], 0.5);
        assert_eq!(optim2.v[0][1], 0.25);
    }
}
