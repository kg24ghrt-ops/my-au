//! Model parameters.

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
    pub fn randn(shape: &[usize], scale: f32, requires_grad: bool) -> Self {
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
pub struct ParamList {
    pub params: Vec<Param>,
}

impl ParamList {
    pub fn new() -> Self {
        Self { params: Vec::new() }
    }
    pub fn push(&mut self, p: Param) {
        self.params.push(p);
    }
    pub fn len(&self) -> usize {
        self.params.len()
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
