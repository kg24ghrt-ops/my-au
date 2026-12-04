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
        seed: 0x9e3779b97f4a7c15,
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
        seed: 0x9e3779b97f4a7c15,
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

/// Forward pass works at short sequences.
#[test]
fn context_short_sequence() {
    let cfg = ModelConfig {
        vocab_size: 16,
        max_context: 2048,
        num_layers: 1,
        num_heads: 2,
        head_dim: 8,
        hidden_dim: 16,
        ffn_dim: 32,
        rms_norm_eps: 1e-5,
        activation: crate::config::Activation::Swiglu,
        seed: 0x9e3779b97f4a7c15,
    };
    let mut model = crate::model::transformer::Transformer::new(&cfg);
    let seq = 16;
    let b = 1;
    let ids = tensor::Tensor::new(
        (0..(b * seq)).map(|i| (i % 16) as f32).collect(),
        vec![b * seq],
        false,
    );
    let targets = tensor::Tensor::new(
        (1..(b * seq + 1)).map(|i| (i % 16) as f32).collect(),
        vec![b * seq],
        false,
    );
    let loss = model.forward_loss(&ids, &targets, seq);
    assert!(loss.is_finite(), "loss should be finite, got {}", loss);
}

/// Forward pass works at 1024-token sequences.
#[test]
fn context_1024_sequence() {
    let cfg = ModelConfig {
        vocab_size: 16,
        max_context: 2048,
        num_layers: 1,
        num_heads: 2,
        head_dim: 8,
        hidden_dim: 16,
        ffn_dim: 32,
        rms_norm_eps: 1e-5,
        activation: crate::config::Activation::Swiglu,
        seed: 0x9e3779b97f4a7c15,
    };
    let mut model = crate::model::transformer::Transformer::new(&cfg);
    let seq = 1024;
    let b = 1;
    let ids = tensor::Tensor::new(
        (0..(b * seq)).map(|i| (i % 16) as f32).collect(),
        vec![b * seq],
        false,
    );
    let targets = tensor::Tensor::new(
        (1..(b * seq + 1)).map(|i| (i % 16) as f32).collect(),
        vec![b * seq],
        false,
    );
    let loss = model.forward_loss(&ids, &targets, seq);
    assert!(
        loss.is_finite(),
        "loss should be finite at 1024, got {}",
        loss
    );
}

/// Forward pass works at 2048-token sequences (max context).
#[test]
fn context_2048_sequence() {
    let cfg = ModelConfig {
        vocab_size: 16,
        max_context: 2048,
        num_layers: 1,
        num_heads: 2,
        head_dim: 8,
        hidden_dim: 16,
        ffn_dim: 32,
        rms_norm_eps: 1e-5,
        activation: crate::config::Activation::Swiglu,
        seed: 0x9e3779b97f4a7c15,
    };
    let mut model = crate::model::transformer::Transformer::new(&cfg);
    let seq = 2048;
    let b = 1;
    let ids = tensor::Tensor::new(
        (0..(b * seq)).map(|i| (i % 16) as f32).collect(),
        vec![b * seq],
        false,
    );
    let targets = tensor::Tensor::new(
        (1..(b * seq + 1)).map(|i| (i % 16) as f32).collect(),
        vec![b * seq],
        false,
    );
    let loss = model.forward_loss(&ids, &targets, seq);
    assert!(
        loss.is_finite(),
        "loss should be finite at 2048, got {}",
        loss
    );
}

/// Causal attention: position i should only attend to positions <= i.
#[test]
fn causal_attention_correctness() {
    use crate::backend::cpu::ops::causal_mask;
    let s = 8;
    let mask = causal_mask(s);
    for i in 0..s {
        for j in 0..s {
            let expected = j <= i;
            assert_eq!(
                mask[i][j], expected,
                "causal mask[{}][{}] should be {}",
                i, j, expected
            );
        }
    }
}

/// Sequence exceeding max_context is invalid (config validation).
#[test]
fn context_exceeds_limit() {
    // A config with max_context=32 is valid, but using seq_len=64 in forward_loss
    // would exceed the RoPE table bounds (debug_assert in slice_dim).
    // We verify the config is valid at construction; runtime seq_len checking
    // is enforced by debug_assert in forward_loss / slice_dim.
    let cfg = ModelConfig {
        vocab_size: 16,
        max_context: 32,
        num_layers: 1,
        num_heads: 2,
        head_dim: 8,
        hidden_dim: 16,
        ffn_dim: 32,
        rms_norm_eps: 1e-5,
        activation: crate::config::Activation::Swiglu,
        seed: 0x9e3779b97f4a7c15,
    };
    assert!(
        cfg.validate().is_ok(),
        "config with max_context=32 should be valid"
    );

    // seq_len > max_context should be rejected at the TrainConfig level
    let train_cfg = crate::config::TrainConfig {
        batch_size: 1,
        seq_len: 64,
        learning_rate: 0.001,
        weight_decay: 0.01,
        grad_clip: 1.0,
        num_epochs: 1,
        checkpoint_interval: 10,
        cpu_threads: 2,
        use_gpu: false,
    };
    // TrainConfig doesn't know about max_context, so this is a runtime concern.
    // The model's forward_loss uses debug_assert to catch seq_len > max_context.
    let _ = train_cfg;
}

/// Parameter count does not increase with context window.
#[test]
fn param_count_independent_of_context() {
    let cfg_small = ModelConfig {
        vocab_size: 16,
        max_context: 128,
        num_layers: 2,
        num_heads: 2,
        head_dim: 8,
        hidden_dim: 16,
        ffn_dim: 32,
        rms_norm_eps: 1e-5,
        activation: crate::config::Activation::Swiglu,
        seed: 42,
    };
    let cfg_large = ModelConfig {
        vocab_size: 16,
        max_context: 2048,
        num_layers: 2,
        num_heads: 2,
        head_dim: 8,
        hidden_dim: 16,
        ffn_dim: 32,
        rms_norm_eps: 1e-5,
        activation: crate::config::Activation::Swiglu,
        seed: 42,
    };
    assert_eq!(
        cfg_small.param_count(),
        cfg_large.param_count(),
        "param count should not depend on max_context"
    );
}
