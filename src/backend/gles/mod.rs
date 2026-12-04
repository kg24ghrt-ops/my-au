//! OpenGL ES 3.2 backend stub (not used for compute on this target).

#[derive(Debug)]
pub struct GlesContext;

impl GlesContext {
    pub fn new() -> Result<Self, String> {
        Err("GLES 3.2 compute backend not implemented; Vulkan 1.1 is the GPU target".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gles_stub() {
        let _ = GlesContext::new().unwrap_err();
    }
}
