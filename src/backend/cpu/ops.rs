//! Model-agnostic math ops built on the CPU tensor engine.

use crate::backend::cpu::tensor::{self, accum_grad, TensorHandle};

// ==== embedding lookup ====

/// Embedding lookup: `out[b, i, :] = weight[ids[b, i], :]`. `ids` flattened [b*s] ints stored as f32.
/// Returns [b, s, d]. Gradient scatters into `weight.grad`.
pub fn embedding(weight: &TensorHandle, ids: &TensorHandle, b: usize, s: usize) -> TensorHandle {
    let weight = weight.clone();
    let ids = ids.clone();
    let vocab = weight.shape[0];
    let dim = weight.shape[1];
    let mut data = vec![0.0f32; b * s * dim];
    for i in 0..(b * s) {
        let id = ids.data[i] as usize;
        debug_assert!(id < vocab, "embedding: id out of range");
        let base = i * dim;
        for j in 0..dim {
            data[base + j] = weight.data[id * dim + j];
        }
    }
    let out = TensorHandle::clone(&tensor::Tensor::new(
        data,
        vec![b, s, dim],
        weight.requires_grad,
    ));
    if weight.requires_grad {
        let out_rc = out.clone();
        let w_data_len = weight.data.len();
        let dim_c = dim;
        out.add_child(&weight);
        *out.backward.borrow_mut() = Some(Box::new(move || {
            let og = out_rc.grad_opt().unwrap();
            let mut g = vec![0.0f32; w_data_len];
            for i in 0..(b * s) {
                let id = ids.data[i] as usize;
                let base = i * dim_c;
                for j in 0..dim_c {
                    g[id * dim_c + j] += og[base + j];
                }
            }
            accum_grad(&weight, g);
        }));
    }
    out
}

// ==== rope ====

/// Rotary positional embedding: rotate interleaved pairs (x0,x1) by (cos, sin).
/// `t`: [..., D] (D even). `cos`/`sin`: [..., D/2] aligned to pairs.
pub fn rope_rotate(t: &TensorHandle, cos: &TensorHandle, sin: &TensorHandle) -> TensorHandle {
    let t = t.clone();
    let cos = cos.clone();
    let sin = sin.clone();
    use crate::backend::cpu::tensor::{add, mul, slice_first, sub};
    let d = t.shape[t.shape.len() - 1];
    let s = t.shape[t.shape.len() - 2];
    debug_assert_eq!(d % 2, 0, "rope: even dim required");
    let cos = slice_first(&cos, 0, s);
    let sin = slice_first(&sin, 0, s);
    let x1 = gather_pairs(&t, 0, d);
    let x2 = gather_pairs(&t, 1, d);
    let out_even = sub(&mul(&x1, &cos), &mul(&x2, &sin));
    let out_odd = add(&mul(&x1, &sin), &mul(&x2, &cos));
    scatter_interleave(&out_even, &out_odd, d)
}

fn gather_pairs(t: &TensorHandle, offset: usize, dim_len: usize) -> TensorHandle {
    let t = t.clone();
    let last = t.shape.len() - 1;
    let count = ((dim_len - offset + 1) / 2).max(1);
    let mut shape = t.shape.clone();
    shape[last] = count;
    let strides = t.strides();
    let mut data = Vec::with_capacity(shape.iter().product());
    let total = shape.iter().product();
    let mut coords = vec![0usize; shape.len()];
    for o_idx in 0..total {
        let mut rem = o_idx;
        for i in (0..shape.len()).rev() {
            coords[i] = rem % shape[i];
            rem /= shape[i];
        }
        let mut i_idx = 0usize;
        for (i, c) in coords.iter().enumerate() {
            let cc = if i == last { offset + c * 2 } else { *c };
            i_idx += cc * strides[i];
        }
        data.push(t.data[i_idx]);
    }
    let out = tensor::Tensor::new(data, shape.clone(), t.requires_grad);
    if t.requires_grad {
        let out_rc = out.clone();
        let strides = strides;
        let t_shape = t.shape.clone();
        let shape = shape;
        let offset = offset;
        out.add_child(&t);
        *out.backward.borrow_mut() = Some(Box::new(move || {
            let og = out_rc.grad_opt().unwrap();
            let mut g = vec![0.0f32; t_shape.iter().product()];
            for o_idx in 0..og.len() {
                let mut coords = vec![0usize; shape.len()];
                let mut rem = o_idx;
                for i in (0..shape.len()).rev() {
                    coords[i] = rem % shape[i];
                    rem /= shape[i];
                }
                let mut i_idx = 0usize;
                for (i, c) in coords.iter().enumerate() {
                    let cc = if i == last { offset + c * 2 } else { *c };
                    i_idx += cc * strides[i];
                }
                g[i_idx] += og[o_idx];
            }
            accum_grad(&t, g);
        }));
    }
    out
}

fn scatter_interleave(even: &TensorHandle, odd: &TensorHandle, d: usize) -> TensorHandle {
    let even = even.clone();
    let odd = odd.clone();
    let mut shape = even.shape.clone();
    let last = shape.len() - 1;
    shape[last] = d;
    let total = shape.iter().product();
    let e_strides = strides_of(&even.shape);
    let o_strides = strides_of(&odd.shape);
    let mut data = vec![0.0f32; total];
    let mut coords = vec![0usize; shape.len()];
    for o_idx in 0..total {
        let mut rem = o_idx;
        for i in (0..shape.len()).rev() {
            coords[i] = rem % shape[i];
            rem /= shape[i];
        }
        let li = coords[shape.len() - 1];
        let mut e_lin = 0usize;
        let mut o_lin = 0usize;
        for (i, c) in coords.iter().enumerate().take(shape.len() - 1) {
            e_lin += c * e_strides[i];
            o_lin += c * o_strides[i];
        }
        data[o_idx] = if li % 2 == 0 {
            even.data[e_lin]
        } else {
            odd.data[o_lin]
        };
    }
    let out = tensor::Tensor::new(data, shape.clone(), even.requires_grad || odd.requires_grad);
    if even.requires_grad || odd.requires_grad {
        let out_rc = out.clone();
        let e_strides = e_strides;
        let o_strides = o_strides;
        let shape_c = shape.clone();
        let e_data_len = even.data.len();
        let o_data_len = odd.data.len();
        out.add_child(&even);
        out.add_child(&odd);
        *out.backward.borrow_mut() = Some(Box::new(move || {
            let og = out_rc.grad_opt().unwrap();
            let mut ge = vec![0.0f32; e_data_len];
            let mut go = vec![0.0f32; o_data_len];
            let mut coords = vec![0usize; shape_c.len()];
            for o_idx in 0..og.len() {
                let mut rem = o_idx;
                for i in (0..shape_c.len()).rev() {
                    coords[i] = rem % shape_c[i];
                    rem /= shape_c[i];
                }
                let li = coords[shape_c.len() - 1];
                let mut e_lin = 0usize;
                let mut o_lin = 0usize;
                for (i, c) in coords.iter().enumerate().take(shape_c.len() - 1) {
                    e_lin += c * e_strides[i];
                    o_lin += c * o_strides[i];
                }
                if li % 2 == 0 {
                    ge[e_lin] += og[o_idx];
                } else {
                    go[o_lin] += og[o_idx];
                }
            }
            if even.requires_grad {
                accum_grad(&even, ge);
            }
            if odd.requires_grad {
                accum_grad(&odd, go);
            }
        }));
    }
    out
}

fn strides_of(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

// ==== cross entropy ====

/// Cross-entropy loss over logits: loss = mean(-log softmax(target)).
/// `logits`: [..., V] contiguous last dim, `targets`: [...] int class ids (f32).
/// Returns scalar loss tensor.
pub fn cross_entropy(logits: &TensorHandle, targets: &TensorHandle) -> TensorHandle {
    let logits = logits.clone();
    let targets = targets.clone();
    use crate::backend::cpu::tensor::{div_scalar, sum};
    let shape = logits.shape.clone();
    let v = shape[shape.len() - 1];
    let n_logits = logits.numel();
    let n_targets = targets.numel();
    debug_assert_eq!(
        n_logits / v,
        n_targets,
        "cross_entropy: logits/targets mismatch"
    );
    let mut out_data = vec![0.0f32; n_targets];
    for t_idx in 0..n_targets {
        let target = targets.data[t_idx] as usize;
        debug_assert!(target < v);
        let row_base = t_idx * v;
        let mut max = f32::NEG_INFINITY;
        for d in 0..v {
            if logits.data[row_base + d] > max {
                max = logits.data[row_base + d];
            }
        }
        let mut sum_exp = 0.0f32;
        for d in 0..v {
            sum_exp += (logits.data[row_base + d] - max).exp();
        }
        let log_sum_exp = max + sum_exp.ln();
        out_data[t_idx] = log_sum_exp - logits.data[row_base + target];
    }
    let loss = sum(&tensor::Tensor::new(
        out_data.clone(),
        vec![n_targets],
        false,
    ));
    let mean = div_scalar(&loss, n_targets as f32);
    let out = mean;
    if logits.requires_grad {
        let out_rc = out.clone();
        let logits_data = logits.data.clone();
        let v_c = v;
        let n_t = n_targets;
        out.add_child(&logits);
        *out.backward.borrow_mut() = Some(Box::new(move || {
            let og = out_rc.grad_opt().unwrap()[0];
            let n = n_t as f32;
            let mut g = vec![0.0f32; logits_data.len()];
            for t_idx in 0..n_t {
                let target = targets.data[t_idx] as usize;
                let row_base = t_idx * v_c;
                let mut max = f32::NEG_INFINITY;
                for d in 0..v_c {
                    if logits_data[row_base + d] > max {
                        max = logits_data[row_base + d];
                    }
                }
                let mut sum_exp = 0.0f32;
                let mut sm = vec![0.0f32; v_c];
                for d in 0..v_c {
                    let vv = (logits_data[row_base + d] - max).exp();
                    sm[d] = vv;
                    sum_exp += vv;
                }
                for d in 0..v_c {
                    let onehot = if d == target { 1.0f32 } else { 0.0 };
                    g[row_base + d] = (og / n) * (sm[d] / sum_exp - onehot);
                }
            }
            accum_grad(&logits, g);
        }));
    }
    out
}

/// Causal (lower-triangular) mask: `mask[i][j] = j <= i`.
pub fn causal_mask(t: usize) -> Vec<Vec<bool>> {
    (0..t).map(|i| (0..t).map(|j| j <= i).collect()).collect()
}
