//! AdamW optimizer with gradient clipping.

use crate::model::params::ParamList;
use serde::{Deserialize, Serialize};

pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub t: usize,
    /// first and second moments per param
    pub m: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdamWState {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub t: usize,
    pub m: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl AdamW {
    pub fn new(lr: f32, weight_decay: f32, grad_clip: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            grad_clip,
            t: 0,
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    pub fn init(&mut self, params: &ParamList) {
        self.m = params
            .params
            .iter()
            .map(|p| vec![0.0f32; p.numel()])
            .collect();
        self.v = params
            .params
            .iter()
            .map(|p| vec![0.0f32; p.numel()])
            .collect();
    }

    /// Clip gradients to global norm, then perform an AdamW step.
    pub fn step(&mut self, params: &mut ParamList) {
        self.t += 1;
        // 1) compute global grad norm
        let mut total_norm_sq = 0.0f32;
        for p in &params.params {
            if let Some(g) = &p.grad {
                for x in g {
                    total_norm_sq += x * x;
                }
            }
        }
        let total_norm = total_norm_sq.sqrt();
        let clip_coef = if total_norm > self.grad_clip {
            self.grad_clip / (total_norm + 1e-6)
        } else {
            1.0
        };

        let bias_c1 = 1.0 - self.beta1.powi(self.t as i32);
        let bias_c2 = 1.0 - self.beta2.powi(self.t as i32);

        for (i, p) in params.params.iter_mut().enumerate() {
            let grad = match &p.grad {
                Some(g) => g,
                None => continue,
            };
            let n = grad.len();
            let mi = &mut self.m[i];
            let vi = &mut self.v[i];
            for j in 0..n {
                let g = grad[j] * clip_coef;
                mi[j] = self.beta1 * mi[j] + (1.0 - self.beta1) * g;
                vi[j] = self.beta2 * vi[j] + (1.0 - self.beta2) * g * g;
                let m_hat = mi[j] / bias_c1;
                let v_hat = vi[j] / bias_c2;
                let update = m_hat / (v_hat.sqrt() + self.eps) + self.weight_decay * p.data[j];
                p.data[j] -= self.lr * update;
            }
        }
    }

    /// Export optimizer state for checkpointing.
    pub fn state(&self) -> AdamWState {
        AdamWState {
            lr: self.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            weight_decay: self.weight_decay,
            grad_clip: self.grad_clip,
            t: self.t,
            m: self.m.clone(),
            v: self.v.clone(),
        }
    }

    /// Restore optimizer state from a checkpoint.
    pub fn load_state(&mut self, state: AdamWState) -> Result<(), String> {
        self.lr = state.lr;
        self.beta1 = state.beta1;
        self.beta2 = state.beta2;
        self.eps = state.eps;
        self.weight_decay = state.weight_decay;
        self.grad_clip = state.grad_clip;
        self.t = state.t;
        self.m = state.m;
        self.v = state.v;
        Ok(())
    }
}
