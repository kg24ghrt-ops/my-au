//! Compute backends.
//! - `cpu`: reverse-mode autodiff tensor engine (training & inference).
//! - `vulkan`: Vulkan 1.1 compute validation harness (headless, no surface required).
//! - `gles`: reserved stub (OpenGL ES 3.2 not used for compute on this target).

pub mod cpu;
pub mod gles;
pub mod vulkan;
