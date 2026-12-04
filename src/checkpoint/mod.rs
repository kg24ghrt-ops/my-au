//! Checkpoint save / load (serde_json).

use crate::config::ModelConfig;
use crate::model::params::ParamList;
use std::path::Path;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Checkpoint {
    pub config: ModelConfig,
    pub params: Vec<(Vec<usize>, Vec<f32>)>,
}

impl Checkpoint {
    pub fn from_params(params: &ParamList, config: ModelConfig) -> Self {
        let params_data = params
            .params
            .iter()
            .map(|p| (p.shape.clone(), p.data.clone()))
            .collect();
        Self {
            config,
            params: params_data,
        }
    }

    pub fn apply_to_params(&self, params: &mut ParamList) {
        debug_assert_eq!(
            params.params.len(),
            self.params.len(),
            "checkpoint param count mismatch"
        );
        for (p, (shape, data)) in params.params.iter_mut().zip(self.params.iter()) {
            debug_assert_eq!(&p.shape, shape, "checkpoint shape mismatch");
            p.data.clone_from(data);
            p.grad = None;
        }
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let encoded = serde_json::to_vec(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        std::fs::write(path, encoded)
    }

    pub fn load(path: &Path) -> std::io::Result<Self> {
        let encoded = std::fs::read(path)?;
        let ckpt: Checkpoint = serde_json::from_slice(&encoded)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        Ok(ckpt)
    }
}
