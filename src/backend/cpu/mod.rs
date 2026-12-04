//! CPU backend: autodiff tensor engine.

pub mod ops;
pub mod tensor;

pub use ops::{causal_mask, cross_entropy, rope_rotate};
pub use tensor::{
    add, backward, div_scalar, gelu, matmul, mul, neg, reshape, rmsnorm, silu, slice_last, softmax,
    sub, sum, transpose, transpose_last_two, Shape, Tensor, TensorHandle,
};
