//! Transformer block: RMSNorm -> causal self-attention -> residual -> RMSNorm -> FFN -> residual.
//! Param graph tensors are passed in; blocks reference them by index.

use crate::backend::cpu::ops::rope_rotate;
use crate::backend::cpu::tensor::{
    self, add, matmul, mul, reshape, rmsnorm, softmax, transpose, TensorHandle,
};
use crate::config::ModelConfig;

/// Indexes into a param graph tensor vec for one transformer block.
#[derive(Clone)]
pub struct BlockParamIdx {
    pub w_q: usize,
    pub w_k: usize,
    pub w_v: usize,
    pub w_o: usize,
    pub w_gate: usize,
    pub w_up: usize,
    pub w_down: usize,
    pub norm1_g: usize,
    pub norm2_g: usize,
}

#[derive(Clone)]
pub struct TransformerBlock {
    pub idx: BlockParamIdx,
    pub config: ModelConfig,
}

impl TransformerBlock {
    pub fn new(config: &ModelConfig, next_idx: &mut usize) -> Self {
        let d = config.d_model();
        let _ = d;
        let w_q = *next_idx;
        *next_idx += 1;
        let w_k = *next_idx;
        *next_idx += 1;
        let w_v = *next_idx;
        *next_idx += 1;
        let w_o = *next_idx;
        *next_idx += 1;
        let w_gate = *next_idx;
        *next_idx += 1;
        let w_up = *next_idx;
        *next_idx += 1;
        let w_down = *next_idx;
        *next_idx += 1;
        let norm1_g = *next_idx;
        *next_idx += 1;
        let norm2_g = *next_idx;
        *next_idx += 1;
        Self {
            idx: BlockParamIdx {
                w_q,
                w_k,
                w_v,
                w_o,
                w_gate,
                w_up,
                w_down,
                norm1_g,
                norm2_g,
            },
            config: config.clone(),
        }
    }

    pub fn forward(
        &self,
        pg: &[TensorHandle],
        x: &TensorHandle,
        cos: &TensorHandle,
        sin: &TensorHandle,
        neg_inf: f32,
    ) -> TensorHandle {
        let d = self.config.d_model();
        let h = self.config.num_heads;
        let hd = self.config.head_dim;
        let b = x.shape[0];
        let s = x.shape[1];

        let residual = x.clone();
        let xn = rmsnorm(x, &pg[self.idx.norm1_g], self.config.rms_norm_eps, 2);

        let q = matmul(&xn, &pg[self.idx.w_q]);
        let k = matmul(&xn, &pg[self.idx.w_k]);
        let v = matmul(&xn, &pg[self.idx.w_v]);

        let q = reshape(&q, vec![b, s, h, hd]);
        let q = transpose(&q, 1, 2);
        let q = reshape(&q, vec![b * h, s, hd]);
        let k = reshape(&k, vec![b, s, h, hd]);
        let k = transpose(&k, 1, 2);
        let k = reshape(&k, vec![b * h, s, hd]);
        let v = reshape(&v, vec![b, s, h, hd]);
        let v = transpose(&v, 1, 2);
        let v = reshape(&v, vec![b * h, s, hd]);

        let q = rope_rotate(&q, cos, sin);
        let k = rope_rotate(&k, cos, sin);

        let kt = transpose(&k, 1, 2);
        let mut scores = matmul(&q, &kt);
        let scale = 1.0 / (hd as f32).sqrt();
        let scale_t = tensor::Tensor::new(vec![scale; scores.numel()], scores.shape.clone(), false);
        scores = mul(&scores, &scale_t);

        let mask = crate::backend::cpu::ops::causal_mask(s);
        let mut bias_data = vec![0.0f32; s * s];
        for i in 0..s {
            for j in 0..s {
                if !mask[i][j] {
                    bias_data[i * s + j] = neg_inf;
                }
            }
        }
        let bias = tensor::Tensor::new(bias_data, vec![s, s], false);
        scores = add(&scores, &bias);

        let attn = softmax(&scores, 2);
        let attn_v = matmul(&attn, &v);
        let attn_v = reshape(&attn_v, vec![b, h, s, hd]);
        let attn_v = transpose(&attn_v, 1, 2);
        let attn_v = reshape(&attn_v, vec![b, s, d]);
        let attn_out = matmul(&attn_v, &pg[self.idx.w_o]);

        let h = add(&residual, &attn_out);

        let residual2 = h.clone();
        let hn = rmsnorm(&h, &pg[self.idx.norm2_g], self.config.rms_norm_eps, 2);

        let gate = matmul(&hn, &pg[self.idx.w_gate]);
        let up = matmul(&hn, &pg[self.idx.w_up]);
        let gate = crate::backend::cpu::tensor::silu(&gate);
        let ff = mul(&gate, &up);
        let ff = matmul(&ff, &pg[self.idx.w_down]);

        add(&residual2, &ff)
    }
}
