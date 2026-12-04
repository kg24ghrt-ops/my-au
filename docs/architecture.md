# Architecture — PocketMind M1

## Model

Decoder-only Transformer language model (~1.18M parameters).

- 4 transformer decoder blocks
- d_model = 128, 4 attention heads, head_dim = 32
- d_ff = 512, SwiGLU activation
- RMSNorm (eps = 1e-5) before attention and before FFN, with residual connections
- RoPE rotary position encoding (base 10000)
- Causal self-attention (lower-triangular mask)
- Tied input/output embeddings (vocab 1024 x d_model)
- Context length 128

## Parameter count (~1,180,672)

Tied embeddings: vocab * d_model = 1024 * 128 = 131,072

Per layer:
- QKV projections: 3 * d * d = 3 * 128 * 128 = 49,152
- Attention output: d * d = 16,384
- RMSNorm gain (attn): d = 128
- RMSNorm gain (ffn): d = 128
- SwiGLU FFN gate: d * d_ff = 128 * 512 = 65,536
- SwiGLU FFN up: d * d_ff = 65,536
- FFN down: d_ff * d = 65,536

Per layer total ≈ 262,336. 4 layers ≈ 1,049,344.
Plus tied embeddings 131,072 and final norm 128.
Grand total ≈ 1,180,672.

Computed programmatically via `ModelConfig::param_count()` and asserted in tests.

## Data flow

`input_ids (byte tokens) -> Embedding -> [Block x 4] -> RMSNorm -> tied output head -> logits -> cross-entropy loss`.

Autograd: pure-Rust reverse-mode engine in `src/backend/cpu/tensor.rs`. Each forward
builds graph tensors from parameter data; `backward` runs reverse topological order
and accumulates gradients into `Param.grad`; AdamW updates `Param.data`.

## Backends

- `cpu`: the autodiff tensor engine — training and inference backend.
- `vulkan`: headless Vulkan 1.1 compute validation (`ash`) — not wired into training.
- `gles`: stub; not used.

## Extensibility

All dimensions are configurable in `ModelConfig`. Future work (not in M1):
quantization, MoE, dynamic model loading, distributed inference. M1 intentionally
does not implement these.
