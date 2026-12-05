//! CPU autodiff tensor engine (reverse-mode).
//! Pure-Rust, no native dependencies. Runs on Android ARM64 / Termux.

use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

pub type Shape = Vec<usize>;

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

/// A node in the autodiff computation graph.
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Shape,
    pub grad: RefCell<Option<Vec<f32>>>,
    pub backward: RefCell<Option<Box<dyn Fn()>>>,
    pub requires_grad: bool,
    pub id: u64,
    pub children: RefCell<Vec<Rc<Tensor>>>,
}

pub type TensorHandle = Rc<Tensor>;

impl Tensor {
    pub fn new(data: Vec<f32>, shape: Shape, requires_grad: bool) -> TensorHandle {
        Rc::new(Tensor {
            data,
            shape,
            grad: RefCell::new(None),
            backward: RefCell::new(None),
            requires_grad,
            id: next_id(),
            children: RefCell::new(Vec::new()),
        })
    }

    pub fn add_child(&self, child: &TensorHandle) {
        self.children.borrow_mut().push(child.clone());
    }

    pub fn zero_grad(&self) {
        *self.grad.borrow_mut() = None;
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn strides(&self) -> Vec<usize> {
        let mut strides = vec![1usize; self.shape.len()];
        for i in (0..self.shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * self.shape[i + 1];
        }
        strides
    }

    pub fn set_grad(&self, grad: Vec<f32>) {
        *self.grad.borrow_mut() = Some(grad);
    }

    pub fn grad_opt(&self) -> Option<Vec<f32>> {
        self.grad.borrow().clone()
    }
}

pub fn zeros(shape: &[usize], requires_grad: bool) -> TensorHandle {
    let n: usize = shape.iter().product();
    Tensor::new(vec![0.0f32; n], shape.to_vec(), requires_grad)
}

pub fn ones(shape: &[usize], requires_grad: bool) -> TensorHandle {
    let n: usize = shape.iter().product();
    Tensor::new(vec![1.0f32; n], shape.to_vec(), requires_grad)
}

pub fn randn(shape: &[usize], requires_grad: bool, scale: f32) -> TensorHandle {
    let n: usize = shape.iter().product();
    let mut data = Vec::with_capacity(n);
    let mut seed: u64 = 0x9e3779b97f4a7c15;
    for _ in 0..n {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let x = ((seed >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
        data.push(x * scale);
    }
    Tensor::new(data, shape.to_vec(), requires_grad)
}

/// Reverse-mode backprop from `root`.
pub fn backward(root: &TensorHandle) {
    let mut order: Vec<Rc<Tensor>> = Vec::new();
    let mut visited: HashSet<u64> = HashSet::new();
    collect_post_order(root, &mut order, &mut visited);
    if root.grad.borrow().is_none() {
        root.set_grad(vec![1.0f32; root.numel()]);
    }
    for node in order.into_iter().rev() {
        if let Some(b) = node.backward.borrow_mut().take() {
            b();
        }
    }
}

fn collect_post_order(node: &Rc<Tensor>, order: &mut Vec<Rc<Tensor>>, visited: &mut HashSet<u64>) {
    if visited.contains(&node.id) {
        return;
    }
    visited.insert(node.id);
    for child in node.children.borrow().iter() {
        collect_post_order(child, order, visited);
    }
    order.push(node.clone());
}

// ---------- shape helpers ----------

pub fn strides_of(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

/// Right-aligned broadcast result shape, or None if incompatible.
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let n = a.len().max(b.len());
    let pad_a = n - a.len();
    let pad_b = n - b.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let ai = if i < pad_a { 1 } else { a[i - pad_a] };
        let bi = if i < pad_b { 1 } else { b[i - pad_b] };
        let d = if ai == 1 {
            bi
        } else if bi == 1 || ai == bi {
            ai
        } else {
            return None;
        };
        out.push(d);
    }
    Some(out)
}

/// Per-dim broadcast factor for `small` broadcast up to `large` (right-aligned).
pub fn broadcast_factors(large: &Shape, small: &Shape) -> Option<Vec<usize>> {
    if small.len() > large.len() {
        return None;
    }
    let pad = large.len() - small.len();
    let mut factors = vec![1usize; large.len()];
    for (i, s) in small.iter().enumerate() {
        let li = i + pad;
        if large[li] == *s || *s == 1 {
            factors[li] = if *s == 1 { large[li] } else { 1 };
        } else {
            return None;
        }
    }
    Some(factors)
}

/// Gradient merge helper: accumulate `g` into `t`'s grad.
/// Borrows the grad cell once and merges in place to avoid cloning the
/// existing gradient on every accumulation.
pub(crate) fn accum_grad(t: &TensorHandle, g: Vec<f32>) {
    let mut cell = t.grad.borrow_mut();
    match cell.as_mut() {
        Some(p) => {
            for (i, v) in g.iter().enumerate() {
                p[i] += *v;
            }
        }
        None => {
            *cell = Some(g);
        }
    }
}

/// Binary op backward skeleton.
///
/// Reuses a single `coords` buffer across all output elements (no per-element
/// allocation) and takes a linear-index fast path when both inputs have
/// identical, contiguous shapes — the common `add`/`mul` case.
macro_rules! binop {
    ($name:ident, $forward:expr, $da:expr, $db:expr) => {
        pub fn $name(a: &TensorHandle, b: &TensorHandle) -> TensorHandle {
            let a = a.clone();
            let b = b.clone();
            let af = broadcast_factors(&a.shape, &b.shape);
            let bf = broadcast_factors(&b.shape, &a.shape);
            let out_shape = broadcast_shape(&a.shape, &b.shape)
                .expect(concat!(stringify!($name), ": incompatible shapes"));
            let n_out = out_shape.iter().product();
            let mut data = vec![0.0f32; n_out];
            let a_pad = out_shape.len().saturating_sub(a.shape.len());
            let b_pad = out_shape.len().saturating_sub(b.shape.len());
            let a_strides = strides_of(&a.shape);
            let b_strides = strides_of(&b.shape);
            // Reusable coordinate buffer shared with the backward closure via RefCell
            // (backward is `dyn Fn()`, so captured locals can't be mutated directly).
            let coords = std::cell::RefCell::new(vec![0usize; out_shape.len()]);

            // Fast path: identical contiguous shapes -> pure linear indexing.
            let mut a_contig = true;
            let mut acc = 1usize;
            for i in (0..a.shape.len()).rev() {
                if a_strides[i] != acc {
                    a_contig = false;
                    break;
                }
                acc *= a.shape[i];
            }
            let mut b_contig = true;
            let mut acc = 1usize;
            for i in (0..b.shape.len()).rev() {
                if b_strides[i] != acc {
                    b_contig = false;
                    break;
                }
                acc *= b.shape[i];
            }
            let fast = a.shape == b.shape && a.shape == out_shape && a_contig && b_contig;

            if fast {
                for o_idx in 0..n_out {
                    data[o_idx] = $forward(&a.data[o_idx], &b.data[o_idx]);
                }
            } else {
                for o_idx in 0..n_out {
                    let mut rem = o_idx;
                    {
                        let mut c = coords.borrow_mut();
                        for i in (0..out_shape.len()).rev() {
                            c[i] = rem % out_shape[i];
                            rem /= out_shape[i];
                        }
                    }
                    let mut ai = 0usize;
                    let mut bi = 0usize;
                    let cr = coords.borrow();
                    for (i, c) in cr.iter().enumerate() {
                        if i >= a_pad {
                            let ti = i - a_pad;
                            if af.as_ref().map(|f| f[i]).unwrap_or(1) == 1 {
                                ai += *c * a_strides[ti];
                            }
                        }
                        if i >= b_pad {
                            let ti = i - b_pad;
                            if bf.as_ref().map(|f| f[i]).unwrap_or(1) == 1 {
                                bi += *c * b_strides[ti];
                            }
                        }
                    }
                    data[o_idx] = $forward(&a.data[ai], &b.data[bi]);
                }
            }

            let requires_grad = a.requires_grad || b.requires_grad;
            let out = Tensor::new(data, out_shape.clone(), requires_grad);
            if requires_grad {
                let out_rc = out.clone();
                let af = af.unwrap_or_default();
                let bf = bf.unwrap_or_default();
                out.add_child(&a);
                out.add_child(&b);
                *out.backward.borrow_mut() = Some(Box::new(move || {
                    let og = out_rc.grad_opt().unwrap();
                    if a.requires_grad {
                        let mut g = vec![0.0f32; a.data.len()];
                        if fast {
                            for o_idx in 0..og.len() {
                                g[o_idx] += $da(&og[o_idx], &b.data[o_idx]);
                            }
                        } else {
                            for o_idx in 0..og.len() {
                                let mut rem = o_idx;
                                {
                                    let mut c = coords.borrow_mut();
                                    for i in (0..out_shape.len()).rev() {
                                        c[i] = rem % out_shape[i];
                                        rem /= out_shape[i];
                                    }
                                }
                                let mut ai = 0usize;
                                let mut valid = true;
                                let cr = coords.borrow();
                                for (i, c) in cr.iter().enumerate() {
                                    if i < a_pad {
                                        continue;
                                    }
                                    let ti = i - a_pad;
                                    if af.get(i).copied().unwrap_or(1) > 1 {
                                        if *c != 0 {
                                            valid = false;
                                            break;
                                        }
                                    } else {
                                        ai += *c * a_strides[ti];
                                    }
                                }
                                drop(cr);
                                if valid {
                                    g[ai] += $da(
                                        &og[o_idx],
                                        &b.data[bi_for(&bf, &b_strides, b_pad, &coords.borrow())],
                                    );
                                }
                            }
                        }
                        accum_grad(&a, g);
                    }
                    if b.requires_grad {
                        let mut g = vec![0.0f32; b.data.len()];
                        if fast {
                            for o_idx in 0..og.len() {
                                g[o_idx] += $db(&a.data[o_idx], &og[o_idx]);
                            }
                        } else {
                            for o_idx in 0..og.len() {
                                let mut rem = o_idx;
                                {
                                    let mut c = coords.borrow_mut();
                                    for i in (0..out_shape.len()).rev() {
                                        c[i] = rem % out_shape[i];
                                        rem /= out_shape[i];
                                    }
                                }
                                let mut bi = 0usize;
                                let mut valid = true;
                                let cr = coords.borrow();
                                for (i, c) in cr.iter().enumerate() {
                                    if i < b_pad {
                                        continue;
                                    }
                                    let ti = i - b_pad;
                                    if bf.get(i).copied().unwrap_or(1) > 1 {
                                        if *c != 0 {
                                            valid = false;
                                            break;
                                        }
                                    } else {
                                        bi += *c * b_strides[ti];
                                    }
                                }
                                drop(cr);
                                if valid {
                                    g[bi] += $db(
                                        &a.data[ai_for(&af, &a_strides, a_pad, &coords.borrow())],
                                        &og[o_idx],
                                    );
                                }
                            }
                        }
                        accum_grad(&b, g);
                    }
                }));
            }
            out
        }
    };
}

fn ai_for(af: &[usize], a_strides: &[usize], a_pad: usize, coords: &[usize]) -> usize {
    let mut ai = 0usize;
    for (i, c) in coords.iter().enumerate() {
        if i < a_pad {
            continue;
        }
        let ti = i - a_pad;
        if af.get(i).copied().unwrap_or(1) == 1 {
            ai += *c * a_strides[ti];
        }
    }
    ai
}

fn bi_for(bf: &[usize], b_strides: &[usize], b_pad: usize, coords: &[usize]) -> usize {
    let mut bi = 0usize;
    for (i, c) in coords.iter().enumerate() {
        if i < b_pad {
            continue;
        }
        let ti = i - b_pad;
        if bf.get(i).copied().unwrap_or(1) == 1 {
            bi += *c * b_strides[ti];
        }
    }
    bi
}

binop!(
    add,
    |x, y| x + y,
    |og: &f32, _bv: &f32| *og,
    |_av: &f32, og: &f32| *og
);
binop!(
    mul,
    |x, y| x * y,
    |og: &f32, bv: &f32| *og * *bv,
    |av: &f32, og: &f32| *av * *og
);

pub fn neg(t: &TensorHandle) -> TensorHandle {
    let t = t.clone();
    let data: Vec<f32> = t.data.iter().map(|&x| -x).collect();
    let out = Tensor::new(data, t.shape.clone(), t.requires_grad);
    if t.requires_grad {
        let out_rc = out.clone();
        out.add_child(&t);
        *out.backward.borrow_mut() = Some(Box::new(move || {
            let og = out_rc.grad_opt().unwrap();
            let g: Vec<f32> = og.iter().map(|&x| -x).collect();
            accum_grad(&t, g);
        }));
    }
    out
}

pub fn sub(a: &TensorHandle, b: &TensorHandle) -> TensorHandle {
    add(a, &neg(b))
}

pub fn div_scalar(t: &TensorHandle, s: f32) -> TensorHandle {
    let t = t.clone();
    let data: Vec<f32> = t.data.iter().map(|&x| x / s).collect();
    let out = Tensor::new(data, t.shape.clone(), t.requires_grad);
    if t.requires_grad {
        let out_rc = out.clone();
        let s2 = s;
        out.add_child(&t);
        *out.backward.borrow_mut() = Some(Box::new(move || {
            let og = out_rc.grad_opt().unwrap();
            let g: Vec<f32> = og.iter().map(|&x| x / s2).collect();
            accum_grad(&t, g);
        }));
    }
    out
}

pub fn sum(t: &TensorHandle) -> TensorHandle {
    let t = t.clone();
    let s: f32 = t.data.iter().sum();
    let out = Tensor::new(vec![s], vec![1], t.requires_grad);
    if t.requires_grad {
        let out_rc = out.clone();
        let n = t.data.len();
        out.add_child(&t);
        *out.backward.borrow_mut() = Some(Box::new(move || {
            let og = out_rc.grad_opt().unwrap()[0];
            let g = vec![og; n];
            accum_grad(&t, g);
        }));
    }
    out
}

// ---------- reshape / transpose / slice ----------

pub fn reshape(t: &TensorHandle, shape: Shape) -> TensorHandle {
    let t = t.clone();
    debug_assert_eq!(t.numel(), shape.iter().product::<usize>());
    let out = Tensor::new(t.data.clone(), shape.clone(), t.requires_grad);
    if t.requires_grad {
        let out_rc = out.clone();
        out.add_child(&t);
        *out.backward.borrow_mut() = Some(Box::new(move || {
            let og = out_rc.grad_opt().unwrap();
            accum_grad(&t, og.clone());
        }));
    }
    out
}

pub fn transpose(t: &TensorHandle, dim1: usize, dim2: usize) -> TensorHandle {
    let t = t.clone();
    debug_assert!(dim1 < t.shape.len() && dim2 < t.shape.len() && dim1 != dim2);
    let mut shape = t.shape.clone();
    shape.swap(dim1, dim2);
    let old_strides = t.strides();
    let mut data = vec![0.0f32; t.numel()];
    for o_idx in 0..data.len() {
        let mut coords = vec![0usize; shape.len()];
        let mut rem = o_idx;
        for i in (0..shape.len()).rev() {
            coords[i] = rem % shape[i];
            rem /= shape[i];
        }
        let mut ic = coords.clone();
        ic.swap(dim1, dim2);
        let i_idx = ic
            .iter()
            .zip(old_strides.iter())
            .map(|(c, s)| c * s)
            .sum::<usize>();
        data[o_idx] = t.data[i_idx];
    }
    let out = Tensor::new(data, shape.clone(), t.requires_grad);
    if t.requires_grad {
        let out_rc = out.clone();
        let old_strides = old_strides;
        let t_shape = t.shape.clone();
        let shape = shape;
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
                let mut ic = coords.clone();
                ic.swap(dim1, dim2);
                let i_idx = ic
                    .iter()
                    .zip(old_strides.iter())
                    .map(|(c, s)| c * s)
                    .sum::<usize>();
                g[i_idx] += og[o_idx];
            }
            accum_grad(&t, g);
        }));
    }
    out
}

pub fn transpose_last_two(t: &TensorHandle) -> TensorHandle {
    let r = t.shape.len();
    debug_assert!(r >= 2);
    transpose(t, r - 2, r - 1)
}

// ---------- batched matmul ----------

/// Batched matmul: `a [..., m, k] @ b [..., k, n] -> [..., m, n]`.
/// Batch dims are right-aligned and broadcast (a length-1 or missing dim broadcasts).
pub fn matmul(a: &TensorHandle, b: &TensorHandle) -> TensorHandle {
    let a = a.clone();
    let b = b.clone();
    let a_rank = a.shape.len();
    let b_rank = b.shape.len();
    debug_assert!(a_rank >= 2 && b_rank >= 2);
    let m = a.shape[a_rank - 2];
    let k = a.shape[a_rank - 1];
    let n = b.shape[b_rank - 1];
    debug_assert_eq!(b.shape[b_rank - 2], k, "matmul: inner dims must match");
    let a_batch = &a.shape[..a_rank - 2];
    let b_batch = &b.shape[..b_rank - 2];
    let ba = a_batch.len();
    let bb = b_batch.len();
    let bmax = ba.max(bb);
    // right-align batch dims, pad shorter with 1 on the left
    let mut ab = vec![1usize; bmax];
    for (i, &d) in a_batch.iter().enumerate() {
        ab[bmax - ba + i] = d;
    }
    let mut bbv = vec![1usize; bmax];
    for (i, &d) in b_batch.iter().enumerate() {
        bbv[bmax - bb + i] = d;
    }
    // broadcast batch shape
    let mut batch_shape = vec![1usize; bmax];
    for i in 0..bmax {
        batch_shape[i] = if ab[i] == 1 {
            bbv[i]
        } else if bbv[i] == 1 || ab[i] == bbv[i] {
            ab[i]
        } else {
            panic!(
                "matmul: incompatible batch dims {:?} vs {:?}",
                a_batch, b_batch
            )
        };
    }
    let batch: usize = batch_shape.iter().product();
    let a_batch_strides = strides_of(a_batch);
    let b_batch_strides = strides_of(b_batch);
    // precompute per-batch-element data offsets (decode once, outside hot loop)
    let mut a_offsets = vec![0usize; batch];
    let mut b_offsets = vec![0usize; batch];
    for bt in 0..batch {
        let mut coords = vec![0usize; bmax];
        let mut rem = bt;
        for i in (0..bmax).rev() {
            coords[i] = rem % batch_shape[i];
            rem /= batch_shape[i];
        }
        let mut a_bt = 0usize;
        let mut b_bt = 0usize;
        for i in 0..ba {
            let bi = bmax - ba + i;
            if ab[bi] != 1 {
                a_bt += coords[bi] * a_batch_strides[i];
            }
        }
        for i in 0..bb {
            let bi = bmax - bb + i;
            if bbv[bi] != 1 {
                b_bt += coords[bi] * b_batch_strides[i];
            }
        }
        a_offsets[bt] = a_bt * m * k;
        b_offsets[bt] = b_bt * k * n;
    }
    let mut data = vec![0.0f32; batch * m * n];
    let mut acc = vec![0.0f32; n];
    // cache-friendly (i, p, j): b row is contiguous in j
    for bt in 0..batch {
        let a_off = a_offsets[bt];
        let b_off = b_offsets[bt];
        let out_base = bt * m * n;
        for i in 0..m {
            let a_row = a_off + i * k;
            let out_row = out_base + i * n;
            for j in 0..n {
                acc[j] = 0.0f32;
            }
            for p in 0..k {
                let av = a.data[a_row + p];
                let b_row = b_off + p * n;
                for j in 0..n {
                    acc[j] += av * b.data[b_row + j];
                }
            }
            data[out_row..out_row + n].copy_from_slice(&acc[..n]);
        }
    }
    let requires_grad = a.requires_grad || b.requires_grad;
    let out_shape: Vec<usize> = batch_shape.iter().cloned().chain([m, n]).collect();
    let out = Tensor::new(data, out_shape.clone(), requires_grad);
    if requires_grad {
        let out_rc = out.clone();
        let a_batch = a_batch.to_vec();
        let b_batch = b_batch.to_vec();
        let a_batch_strides = strides_of(&a_batch[..]);
        let b_batch_strides = strides_of(&b_batch[..]);
        out.add_child(&a);
        out.add_child(&b);
        *out.backward.borrow_mut() = Some(Box::new(move || {
            let og = out_rc.grad_opt().unwrap();
            let mut ga = if a.requires_grad {
                Some(vec![0.0f32; a.data.len()])
            } else {
                None
            };
            let mut gb = if b.requires_grad {
                Some(vec![0.0f32; b.data.len()])
            } else {
                None
            };
            // recompute per-batch offsets inside the backward closure
            let mut a_offsets = vec![0usize; batch];
            let mut b_offsets = vec![0usize; batch];
            for bt in 0..batch {
                let mut coords = vec![0usize; bmax];
                let mut rem = bt;
                for i in (0..bmax).rev() {
                    coords[i] = rem % batch_shape[i];
                    rem /= batch_shape[i];
                }
                let mut a_bt = 0usize;
                let mut b_bt = 0usize;
                for i in 0..ba {
                    let bi = bmax - ba + i;
                    if a_batch[i] != 1 {
                        a_bt += coords[bi] * a_batch_strides[i];
                    }
                }
                for i in 0..bb {
                    let bi = bmax - bb + i;
                    if b_batch[i] != 1 {
                        b_bt += coords[bi] * b_batch_strides[i];
                    }
                }
                a_offsets[bt] = a_bt * m * k;
                b_offsets[bt] = b_bt * k * n;
            }
            // grad w.r.t. a: ga[i,p] = sum_j og[i,j] * b[p,j]  (b contiguous in j)
            if let Some(ref mut ga) = ga {
                for bt in 0..batch {
                    let a_off = a_offsets[bt];
                    let b_off = b_offsets[bt];
                    let out_base = bt * m * n;
                    for i in 0..m {
                        let out_row = out_base + i * n;
                        for p in 0..k {
                            let mut acc = 0.0f32;
                            let b_row = b_off + p * n;
                            for j in 0..n {
                                acc += og[out_row + j] * b.data[b_row + j];
                            }
                            ga[a_off + i * k + p] += acc;
                        }
                    }
                }
            }
            // grad w.r.t. b: gb[p,j] = sum_i og[i,j] * a[i,p]  (a contiguous in p)
            if let Some(ref mut gb) = gb {
                for bt in 0..batch {
                    let a_off = a_offsets[bt];
                    let b_off = b_offsets[bt];
                    let out_base = bt * m * n;
                    for i in 0..m {
                        let a_row = a_off + i * k;
                        let out_row = out_base + i * n;
                        for j in 0..n {
                            let g = og[out_row + j];
                            for p in 0..k {
                                gb[b_off + p * n + j] += g * a.data[a_row + p];
                            }
                        }
                    }
                }
            }
            if let Some(ga) = ga {
                accum_grad(&a, ga);
            }
            if let Some(gb) = gb {
                accum_grad(&b, gb);
            }
        }));
    }
    out
}

// ---------- slice last dim ----------

pub fn slice_last(t: &TensorHandle, start: usize, end: usize) -> TensorHandle {
    let t = t.clone();
    debug_assert!(!t.shape.is_empty());
    let last = t.shape.len() - 1;
    debug_assert!(start < end && end <= t.shape[last]);
    let mut shape = t.shape.clone();
    shape[last] = end - start;
    let strides = t.strides();
    let mut data = vec![0.0f32; shape.iter().product()];
    for o_idx in 0..data.len() {
        let mut coords = vec![0usize; shape.len()];
        let mut rem = o_idx;
        for i in (0..shape.len()).rev() {
            coords[i] = rem % shape[i];
            rem /= shape[i];
        }
        let mut i_idx = 0usize;
        for (i, c) in coords.iter().enumerate() {
            let cc = if i == last { c + start } else { *c };
            i_idx += cc * strides[i];
        }
        data[o_idx] = t.data[i_idx];
    }
    let out = Tensor::new(data, shape.clone(), t.requires_grad);
    if t.requires_grad {
        let out_rc = out.clone();
        let strides = strides;
        let t_shape = t.shape.clone();
        let shape = shape;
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
                    let cc = if i == last { c + start } else { *c };
                    i_idx += cc * strides[i];
                }
                g[i_idx] += og[o_idx];
            }
            accum_grad(&t, g);
        }));
    }
    out
}

// ---------- slice along an arbitrary dim ----------

/// Slice `t` along `dim`: `out = t[..., start:end, ...]` along that axis.
pub fn slice_dim(t: &TensorHandle, dim: usize, start: usize, end: usize) -> TensorHandle {
    let t = t.clone();
    debug_assert!(dim < t.shape.len());
    debug_assert!(start < end && end <= t.shape[dim]);
    let mut shape = t.shape.clone();
    shape[dim] = end - start;
    let strides = t.strides();
    let mut data = vec![0.0f32; shape.iter().product()];
    for o_idx in 0..data.len() {
        let mut coords = vec![0usize; shape.len()];
        let mut rem = o_idx;
        for i in (0..shape.len()).rev() {
            coords[i] = rem % shape[i];
            rem /= shape[i];
        }
        let mut i_idx = 0usize;
        for (i, c) in coords.iter().enumerate() {
            let cc = if i == dim { c + start } else { *c };
            i_idx += cc * strides[i];
        }
        data[o_idx] = t.data[i_idx];
    }
    let out = Tensor::new(data, shape.clone(), t.requires_grad);
    if t.requires_grad {
        let out_rc = out.clone();
        let strides = strides;
        let t_shape = t.shape.clone();
        let shape = shape;
        let dim = dim;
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
                    let cc = if i == dim { c + start } else { *c };
                    i_idx += cc * strides[i];
                }
                g[i_idx] += og[o_idx];
            }
            accum_grad(&t, g);
        }));
    }
    out
}

pub fn slice_first(t: &TensorHandle, start: usize, end: usize) -> TensorHandle {
    slice_dim(t, 0, start, end)
}

// ---------- softmax ----------

pub fn softmax(t: &TensorHandle, dim: usize) -> TensorHandle {
    let t = t.clone();
    debug_assert!(dim < t.shape.len());
    let shape = t.shape.clone();
    let dim_size = shape[dim];
    let strides = t.strides();
    let non_dim: Vec<usize> = (0..shape.len()).filter(|&i| i != dim).collect();
    let non_dim_numel: usize = non_dim.iter().map(|&i| shape[i]).product();
    let mut out_data = vec![0.0f32; t.numel()];
    let mut slice = vec![0.0f32; dim_size];
    for si in 0..non_dim_numel {
        let mut coords = vec![0usize; shape.len()];
        let mut rem = si;
        for &i in non_dim.iter().rev() {
            coords[i] = rem % shape[i];
            rem /= shape[i];
        }
        let mut max = f32::NEG_INFINITY;
        for d in 0..dim_size {
            let mut idx = coords.clone();
            idx[dim] = d;
            let lin = idx
                .iter()
                .zip(strides.iter())
                .map(|(c, s)| c * s)
                .sum::<usize>();
            slice[d] = t.data[lin];
            if slice[d] > max {
                max = slice[d];
            }
        }
        let mut sum = 0.0f32;
        for d in 0..dim_size {
            let v = (slice[d] - max).exp();
            slice[d] = v;
            sum += v;
        }
        let inv = 1.0 / sum;
        for d in 0..dim_size {
            let mut idx = coords.clone();
            idx[dim] = d;
            let lin = idx
                .iter()
                .zip(strides.iter())
                .map(|(c, s)| c * s)
                .sum::<usize>();
            out_data[lin] = slice[d] * inv;
        }
    }
    let out = Tensor::new(out_data, shape.clone(), t.requires_grad);
    if t.requires_grad {
        let out_rc = out.clone();
        let shape_c = shape.clone();
        let strides_c = strides;
        let dim_c = dim;
        out.add_child(&t);
        *out.backward.borrow_mut() = Some(Box::new(move || {
            let og = out_rc.grad_opt().unwrap();
            let dim = dim_c;
            let non_dim: Vec<usize> = (0..shape_c.len()).filter(|&i| i != dim).collect();
            let non_dim_numel: usize = non_dim.iter().map(|&i| shape_c[i]).product();
            let mut coords = vec![0usize; shape_c.len()];
            let mut g = vec![0.0f32; t.data.len()];
            for si in 0..non_dim_numel {
                let mut rem = si;
                for &i in non_dim.iter().rev() {
                    coords[i] = rem % shape_c[i];
                    rem /= shape_c[i];
                }
                let mut y = vec![0.0f32; shape_c[dim]];
                let mut gy = vec![0.0f32; shape_c[dim]];
                for d in 0..shape_c[dim] {
                    let mut idx = coords.clone();
                    idx[dim] = d;
                    let lin = idx
                        .iter()
                        .zip(strides_c.iter())
                        .map(|(c, s)| c * s)
                        .sum::<usize>();
                    y[d] = out_rc.data[lin];
                    gy[d] = og[lin];
                }
                let mut s = 0.0f32;
                for d in 0..shape_c[dim] {
                    s += y[d] * gy[d];
                }
                for d in 0..shape_c[dim] {
                    let mut idx = coords.clone();
                    idx[dim] = d;
                    let lin = idx
                        .iter()
                        .zip(strides_c.iter())
                        .map(|(c, s)| c * s)
                        .sum::<usize>();
                    g[lin] += y[d] * (gy[d] - s);
                }
            }
            accum_grad(&t, g);
        }));
    }
    out
}

// ---------- activations ----------

pub fn gelu(t: &TensorHandle) -> TensorHandle {
    let t = t.clone();
    let data: Vec<f32> = t
        .data
        .iter()
        .map(|&x| {
            0.5 * x
                * (1.0
                    + ((2.0f32 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x.powi(3))).tanh())
        })
        .collect();
    let out = Tensor::new(data, t.shape.clone(), t.requires_grad);
    if t.requires_grad {
        let out_rc = out.clone();
        out.add_child(&t);
        *out.backward.borrow_mut() = Some(Box::new(move || {
            let og = out_rc.grad_opt().unwrap();
            let mut g = vec![0.0f32; t.data.len()];
            for (i, &x) in t.data.iter().enumerate() {
                let inner = (2.0f32 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x.powi(3));
                let tanh_inner = inner.tanh();
                let dt = (2.0f32 / std::f32::consts::PI).sqrt() * (1.0 + 3.0 * 0.044715 * x * x);
                let dgelu =
                    0.5 * (1.0 + tanh_inner) + 0.5 * x * (1.0 - tanh_inner * tanh_inner) * dt;
                g[i] = og[i] * dgelu;
            }
            accum_grad(&t, g);
        }));
    }
    out
}

pub fn silu(t: &TensorHandle) -> TensorHandle {
    let t = t.clone();
    let data: Vec<f32> = t.data.iter().map(|&x| x / (1.0 + (-x).exp())).collect();
    let out = Tensor::new(data, t.shape.clone(), t.requires_grad);
    if t.requires_grad {
        let out_rc = out.clone();
        out.add_child(&t);
        *out.backward.borrow_mut() = Some(Box::new(move || {
            let og = out_rc.grad_opt().unwrap();
            let mut g = vec![0.0f32; t.data.len()];
            for (i, &x) in t.data.iter().enumerate() {
                let s = 1.0 / (1.0 + (-x).exp());
                g[i] = og[i] * s * (1.0 + x * (1.0 - s));
            }
            accum_grad(&t, g);
        }));
    }
    out
}

// ---------- rmsnorm ----------

pub fn rmsnorm(t: &TensorHandle, weight: &TensorHandle, eps: f32, dim: usize) -> TensorHandle {
    let t = t.clone();
    let weight = weight.clone();
    debug_assert!(dim < t.shape.len());
    let shape = t.shape.clone();
    let dim_size = shape[dim];
    let strides = t.strides();
    let n = t.numel();
    let non_dim: Vec<usize> = (0..shape.len()).filter(|&i| i != dim).collect();
    let non_dim_numel: usize = non_dim.iter().map(|&i| shape[i]).product();
    let mut out_data = vec![0.0f32; n];
    let mut rms_sq = vec![0.0f32; non_dim_numel];
    for si in 0..non_dim_numel {
        let mut coords = vec![0usize; shape.len()];
        let mut rem = si;
        for &i in non_dim.iter().rev() {
            coords[i] = rem % shape[i];
            rem /= shape[i];
        }
        let mut sq = 0.0f32;
        for d in 0..dim_size {
            let mut idx = coords.clone();
            idx[dim] = d;
            let lin = idx
                .iter()
                .zip(strides.iter())
                .map(|(c, s)| c * s)
                .sum::<usize>();
            sq += t.data[lin] * t.data[lin];
        }
        rms_sq[si] = sq / dim_size as f32;
    }
    for si in 0..non_dim_numel {
        let mut coords = vec![0usize; shape.len()];
        let mut rem = si;
        for &i in non_dim.iter().rev() {
            coords[i] = rem % shape[i];
            rem /= shape[i];
        }
        let denom = (rms_sq[si] + eps).sqrt();
        for d in 0..dim_size {
            let mut idx = coords.clone();
            idx[dim] = d;
            let lin = idx
                .iter()
                .zip(strides.iter())
                .map(|(c, s)| c * s)
                .sum::<usize>();
            out_data[lin] = t.data[lin] / denom * weight.data[d];
        }
    }
    let requires_grad = t.requires_grad || weight.requires_grad;
    let out = Tensor::new(out_data.clone(), shape.clone(), requires_grad);
    if requires_grad {
        let out_rc = out.clone();
        let shape_c = shape.clone();
        let strides_c = strides;
        let dim_c = dim;
        let eps_c = eps;
        out.add_child(&t);
        out.add_child(&weight);
        *out.backward.borrow_mut() = Some(Box::new(move || {
            let og = out_rc.grad_opt().unwrap();
            let dim = dim_c;
            let eps = eps_c;
            let non_dim: Vec<usize> = (0..shape_c.len()).filter(|&i| i != dim).collect();
            let non_dim_numel: usize = non_dim.iter().map(|&i| shape_c[i]).product();
            let mut coords = vec![0usize; shape_c.len()];
            let mut g = vec![0.0f32; t.data.len()];
            let mut gw = vec![0.0f32; weight.data.len()];
            for si in 0..non_dim_numel {
                let mut rem = si;
                for &i in non_dim.iter().rev() {
                    coords[i] = rem % shape_c[i];
                    rem /= shape_c[i];
                }
                let mut xs = vec![0.0f32; shape_c[dim]];
                let mut gos = vec![0.0f32; shape_c[dim]];
                let mut sq = 0.0f32;
                for d in 0..shape_c[dim] {
                    let mut idx = coords.clone();
                    idx[dim] = d;
                    let lin = idx
                        .iter()
                        .zip(strides_c.iter())
                        .map(|(c, s)| c * s)
                        .sum::<usize>();
                    xs[d] = t.data[lin];
                    gos[d] = og[lin];
                    sq += xs[d] * xs[d];
                }
                let var = sq / shape_c[dim] as f32;
                let denom = (var + eps).sqrt();
                let mut weighted_sum = 0.0f32;
                for d in 0..shape_c[dim] {
                    weighted_sum += gos[d] * weight.data[d] * xs[d];
                }
                for d in 0..shape_c[dim] {
                    let mut idx = coords.clone();
                    idx[dim] = d;
                    let lin = idx
                        .iter()
                        .zip(strides_c.iter())
                        .map(|(c, s)| c * s)
                        .sum::<usize>();
                    g[lin] += gos[d] * weight.data[d] / denom
                        - (xs[d] / (denom.powi(3) * shape_c[dim] as f32)) * weighted_sum;
                }
                for d in 0..shape_c[dim] {
                    gw[d] += gos[d] * xs[d] / denom;
                }
            }
            if t.requires_grad {
                accum_grad(&t, g);
            }
            if weight.requires_grad {
                accum_grad(&weight, gw);
            }
        }));
    }
    out
}
