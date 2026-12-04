//! Training loop: forward, backward, AdamW step, metrics, checkpointing.

use crate::config::{ModelConfig, TrainConfig};
use crate::model::transformer::Transformer;
use crate::optimizer::AdamW;

pub struct TrainState {
    pub model: Transformer,
    pub optim: AdamW,
    pub config: TrainConfig,
    pub step: usize,
    pub history: Vec<f32>,
}

impl TrainState {
    pub fn new(model_config: &ModelConfig, train_config: &TrainConfig) -> Self {
        model_config.validate().expect("invalid model config");
        train_config.validate().expect("invalid train config");
        let model = Transformer::new(model_config);
        let param_count = model_config.param_count();
        eprintln!("[pocketmind] model params: {}", param_count);
        let mut optim = AdamW::new(
            train_config.learning_rate,
            train_config.weight_decay,
            train_config.grad_clip,
        );
        optim.init(&model.params);
        Self {
            model,
            optim,
            config: train_config.clone(),
            step: 0,
            history: Vec::new(),
        }
    }

    pub fn param_count(&self) -> usize {
        self.model.param_count()
    }

    /// Single training step on one batch. Returns the scalar loss.
    pub fn train_step(
        &mut self,
        input_ids: &crate::backend::cpu::tensor::TensorHandle,
        targets: &crate::backend::cpu::tensor::TensorHandle,
    ) -> f32 {
        self.model.zero_grads();
        let loss = self
            .model
            .forward_loss(input_ids, targets, self.config.seq_len);
        self.optim.step(&mut self.model.params);
        self.step += 1;
        self.history.push(loss);
        loss
    }

    /// Evaluate average loss over a set of batches (forward only, no optimizer step).
    pub fn eval_loss(
        &mut self,
        batches: &[(
            &crate::backend::cpu::tensor::TensorHandle,
            &crate::backend::cpu::tensor::TensorHandle,
        )],
    ) -> f32 {
        let mut total = 0.0f32;
        for (ids, tgts) in batches {
            let loss = self.model.forward_loss(ids, tgts, self.config.seq_len);
            total += loss;
        }
        total / batches.len() as f32
    }
}
