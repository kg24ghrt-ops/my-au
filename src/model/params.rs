//! Model parameters.

use rand::Rng;
use rand::RngCore;

/// A trainable parameter: owns its data independently of the autodiff graph.
/// Each forward pass builds graph tensors from `data`; backward writes gradients
/// into `grad`; the optimizer updates `data`.
#[derive(Clone, Debug)]
pub struct Param {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
    pub grad: Option<Vec<f32>>,
    pub requires_grad: bool,
}

impl Param {
    pub fn new(data: Vec<f32>, shape: Vec<usize>, requires_grad: bool) -> Self {
        Self {
            data,
            shape,
            grad: None,
            requires_grad,
        }
    }
    pub fn zeros(shape: &[usize], requires_grad: bool) -> Self {
        let n: usize = shape.iter().product();
        Self::new(vec![0.0f32; n], shape.to_vec(), requires_grad)
    }
    pub fn randn<R: RngCore>(
        rng: &mut R,
        shape: &[usize],
        scale: f32,
        requires_grad: bool,
    ) -> Self {
        let n: usize = shape.iter().product();
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            let x: f32 = rng.gen_range(-1.0..1.0);
            data.push(x * scale);
        }
        Self::new(data, shape.to_vec(), requires_grad)
    }
    pub fn ones(shape: &[usize], requires_grad: bool) -> Self {
        let n: usize = shape.iter().product();
        Self::new(vec![1.0f32; n], shape.to_vec(), requires_grad)
    }
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn zero_grad(&mut self) {
        self.grad = None;
    }
}

/// Collection of all trainable parameters, in a flat order for the optimizer.
#[derive(Default)]
pub struct ParamList {
    pub params: Vec<Param>,
}

impl ParamList {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn push(&mut self, p: Param) {
        self.params.push(p);
    }
    pub fn len(&self) -> usize {
        self.params.len()
    }
    pub fn is_empty(&self) -> bool {
        self.params.is_empty()
    }
    pub fn grads(&self) -> Vec<Option<Vec<f32>>> {
        self.params.iter().map(|p| p.grad.clone()).collect()
    }
    pub fn zero_grads(&mut self) {
        for p in &mut self.params {
            p.zero_grad();
        }
    }
}
