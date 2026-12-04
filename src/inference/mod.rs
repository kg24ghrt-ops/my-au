//! Inference / generation (stub; expanded in Phase G).

use crate::backend::cpu::tensor::TensorHandle;
use crate::model::transformer::Transformer;

pub struct Inference;

impl Inference {
    pub fn greedy_next(_model: &Transformer, _input_ids: &TensorHandle) -> u32 {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inference_stub() {
        let _ = Inference;
    }
}
