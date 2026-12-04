//! Unit tests for core components.

use crate::backend::cpu::tensor::{self};
use crate::backend::cpu::tensor::{add, backward, matmul, mul, sum};
use crate::config::ModelConfig;

#[test]
fn model_param_count_approx_one_million() {
    let cfg = ModelConfig::default();
    let count = cfg.param_count();
    eprintln!("[test] param count: {}", count);
    assert!(
        count > 800_000 && count < 1_600_000,
        "param count {} not ~1M",
        count
    );
}

#[test]
fn tensor_add_backward_smoke() {
    let a = tensor::Tensor::new(vec![1.0, 2.0, 3.0], vec![3], true);
    let b = tensor::Tensor::new(vec![4.0, 5.0, 6.0], vec![3], true);
    let c = add(&a, &b);
    assert_eq!(c.data, vec![5.0, 7.0, 9.0]);
    backward(&c);
    let ga = a.grad_opt().unwrap();
    let gb = b.grad_opt().unwrap();
    assert_eq!(ga, vec![1.0, 1.0, 1.0]);
    assert_eq!(gb, vec![1.0, 1.0, 1.0]);
}

#[test]
fn tensor_matmul_shape() {
    let a = tensor::Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], false);
    let b = tensor::Tensor::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2], false);
    let c = matmul(&a, &b);
    assert_eq!(c.shape, vec![2, 2]);
    assert_eq!(c.data, vec![1.0, 2.0, 3.0, 4.0]);
}

/// Finite-difference gradcheck for y = sum(x * w) where x,w are vectors.
/// dy/dx = w, dy/dw = x.
#[test]
fn gradcheck_elementwise_mul_sum() {
    let x = tensor::Tensor::new(vec![1.0, 2.0, 3.0], vec![3], true);
    let w = tensor::Tensor::new(vec![0.5, -1.0, 2.0], vec![3], true);
    let prod = mul(&x, &w);
    let s = sum(&prod);
    backward(&s);
    let gx = x.grad_opt().unwrap();
    let gw = w.grad_opt().unwrap();
    assert_eq!(gx, vec![0.5, -1.0, 2.0]);
    assert_eq!(gw, vec![1.0, 2.0, 3.0]);
}

/// Gradcheck for matmul: y = x @ w, loss = sum(y).
/// d loss/d x[i,k] = sum_j w[k,j] (row sums of w)
/// d loss/d w[k,j] = sum_i x[i,k] (col sums of x)
#[test]
fn gradcheck_matmul_sum() {
    let x = tensor::Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], true);
    let w = tensor::Tensor::new(vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0], vec![2, 3], true);
    let mw = matmul(&x, &w); // [2,3]
    let s = sum(&mw);
    backward(&s);
    let gx = x.grad_opt().unwrap();
    let gw = w.grad_opt().unwrap();
    assert_eq!(gx, vec![3.0, 7.5, 3.0, 7.5]);
    // d loss/d w[k,j] = sum_i x[i,k] = col sums of x = [4, 6], repeated per row j
    assert_eq!(gw, vec![4.0, 4.0, 4.0, 6.0, 6.0, 6.0]);
}

/// Grad flows through a tiny model forward_loss: embed param grad should be nonzero.
#[test]
fn model_forward_loss_produces_grads() {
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
    };
    let mut model = crate::model::transformer::Transformer::new(&cfg);
    let seq = 4;
    let b = 2;
    let ids = tensor::Tensor::new(
        (0..(b * seq)).map(|i| (i % 8) as f32).collect(),
        vec![b * seq],
        false,
    );
    let targets = tensor::Tensor::new(
        (1..(b * seq + 1)).map(|i| (i % 8) as f32).collect(),
        vec![b * seq],
        false,
    );
    let loss = model.forward_loss(&ids, &targets, seq);
    assert!(loss.is_finite(), "loss should be finite, got {}", loss);
    let embed_grad = model.params.params[0].grad.as_ref();
    assert!(embed_grad.is_some(), "embed grad should be set");
    let g = embed_grad.unwrap();
    let norm: f32 = g.iter().map(|x| x * x).sum::<f32>().sqrt();
    eprintln!("[test] loss={:.6} embed grad norm: {}", loss, norm);
    assert!(
        norm > 1e-6,
        "embed grad norm should be nonzero, got {}",
        norm
    );
}

/// Loss reduces over several steps on a tiny deterministic batch.
#[test]
fn training_loss_reduces() {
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
    };
    let train_cfg = crate::config::TrainConfig {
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
    let mut state = crate::training::train::TrainState::new(&cfg, &train_cfg);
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
    let l0 = state.train_step(&ids, &targets);
    for _ in 0..19 {
        state.train_step(&ids, &targets);
    }
    let l1 = state.history.last().copied().unwrap_or(l0);
    eprintln!("[test] loss: {:.6} -> {:.6}", l0, l1);
    assert!(l1 < l0, "loss should reduce: {:.6} -> {:.6}", l0, l1);
}
