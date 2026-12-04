//! Full Transformer language model.
//! Owns a single `ParamList` (source of truth for param data/grads).
//! Each forward builds graph tensors from `params`, runs backward, writes grads back.

use crate::backend::cpu::ops::{cross_entropy, embedding};
use crate::backend::cpu::tensor::{
    self, backward, matmul, reshape, rmsnorm, slice_last, transpose, TensorHandle,
};
use crate::config::ModelConfig;
use crate::model::block::TransformerBlock;
use crate::model::params::{Param, ParamList};
use rand::Rng;

pub struct Transformer {
    pub params: ParamList,
    pub blocks: Vec<TransformerBlock>,
    pub config: ModelConfig,
    pub cos: TensorHandle,
    pub sin: TensorHandle,
    pub neg_inf: f32,
    pub embed_idx: usize,
    pub norm_g_idx: usize,
}

impl Transformer {
    pub fn new(config: &ModelConfig) -> Self {
        let d = config.d_model();
        let v = config.vocab_size;
        let scale = 1.0 / (d as f32).sqrt();
        let mut rng = rand::thread_rng();
        let mut params = ParamList::new();

        let embed_data: Vec<f32> = (0..(v * d))
            .map(|_| rng.gen_range(-1.0..1.0) * scale)
            .collect();
        let embed_idx = params.params.len();
        params.params.push(Param::new(embed_data, vec![v, d], true));

        let norm_g_idx = params.params.len();
        params.params.push(Param::ones(&[d], true));

        let mut next_idx = norm_g_idx + 1;
        let mut blocks = Vec::new();
        for _ in 0..config.num_layers {
            blocks.push(TransformerBlock::new(config, &mut next_idx));
        }

        // Push block param data in allocation order: w_q, w_k, w_v, w_o, w_gate, w_up, w_down, norm1_g, norm2_g
        for _block in &blocks {
            let d = config.d_model();
            let f = config.ffn_dim;
            let scale = 1.0 / (d as f32).sqrt();
            for (shape, scale_factor) in [
                (vec![d, d], scale),
                (vec![d, d], scale),
                (vec![d, d], scale),
                (vec![d, d], scale),
                (vec![d, f], scale),
                (vec![d, f], scale),
                (vec![f, d], scale * 0.5),
                (vec![d], 1.0),
                (vec![d], 1.0),
            ] {
                let n: usize = shape.iter().product();
                let mut data = Vec::with_capacity(n);
                let mut seed: u64 = 0x9e3779b97f4a7c15;
                let scale = scale_factor;
                for _ in 0..n {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let x = ((seed >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
                    data.push(x * scale);
                }
                params.params.push(Param::new(data, shape, true));
            }
        }

        let neg_inf = -1e9f32;
        let hd = config.head_dim;
        let half = hd / 2;
        let mut cos_data = vec![0.0f32; config.max_context * half];
        let mut sin_data = vec![0.0f32; config.max_context * half];
        for pos in 0..config.max_context {
            for i in 0..half {
                let inv_freq = 1.0f32 / (10000.0f32).powf((2 * i) as f32 / hd as f32);
                let angle = pos as f32 * inv_freq;
                cos_data[pos * half + i] = angle.cos();
                sin_data[pos * half + i] = angle.sin();
            }
        }
        let cos = tensor::Tensor::new(cos_data, vec![config.max_context, half], false);
        let sin = tensor::Tensor::new(sin_data, vec![config.max_context, half], false);

        Self {
            params,
            blocks,
            config: config.clone(),
            cos,
            sin,
            neg_inf,
            embed_idx,
            norm_g_idx,
        }
    }

    pub fn param_count(&self) -> usize {
        self.config.param_count()
    }

    pub fn params(&self) -> &ParamList {
        &self.params
    }

    pub fn params_mut(&mut self) -> &mut ParamList {
        &mut self.params
    }

    pub fn zero_grads(&mut self) {
        self.params.zero_grads();
    }

    /// Build graph tensors from `params.data` in collect order.
    fn param_graphs(&self) -> Vec<TensorHandle> {
        self.params
            .params
            .iter()
            .map(|p| tensor::Tensor::new(p.data.clone(), p.shape.clone(), p.requires_grad))
            .collect()
    }

    /// Forward + cross-entropy loss. Builds graph tensors from params, runs backward,
    /// and writes gradients back into `params.grad`. Returns the scalar loss value.
    pub fn forward_loss(
        &mut self,
        input_ids: &TensorHandle,
        targets: &TensorHandle,
        seq_len: usize,
    ) -> f32 {
        let b = targets.numel() / seq_len;
        let _d = self.config.d_model();
        debug_assert_eq!(input_ids.numel(), b * seq_len);

        let pg = self.param_graphs();
        let embed_t = &pg[self.embed_idx];
        let norm_g_t = &pg[self.norm_g_idx];

        let mut h = embedding(embed_t, input_ids, b, seq_len);
        for block in &self.blocks {
            h = block.forward(&pg, &h, &self.cos, &self.sin, self.neg_inf);
        }
        h = rmsnorm(&h, norm_g_t, self.config.rms_norm_eps, 2);

        let w_t = transpose(embed_t, 0, 1);
        let logits = matmul(&h, &w_t);

        let loss = cross_entropy(&logits, targets);
        backward(&loss);

        // Write gradients back into params (in collect order).
        for (i, p) in self.params.params.iter_mut().enumerate() {
            p.grad = pg[i].grad_opt();
        }

        loss.data[0]
    }

    /// Inference logits for the last position.
    pub fn logits_last(&self, input_ids: &TensorHandle, seq_len: usize) -> TensorHandle {
        let b = input_ids.numel() / seq_len;
        let _d = self.config.d_model();
        let pg = self.param_graphs();
        let embed_t = &pg[self.embed_idx];
        let norm_g_t = &pg[self.norm_g_idx];
        let mut h = embedding(embed_t, input_ids, b, seq_len);
        for block in &self.blocks {
            h = block.forward(&pg, &h, &self.cos, &self.sin, self.neg_inf);
        }
        h = rmsnorm(&h, norm_g_t, self.config.rms_norm_eps, 2);
        let last = slice_last(&h, seq_len - 1, seq_len);
        let last = reshape(&last, vec![b, last.shape[2]]);
        let w_t = transpose(embed_t, 0, 1);
        matmul(&last, &w_t)
    }
}
