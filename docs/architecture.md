# Architecture — PocketMind M1

## Model

Decoder-only Transformer language model (~1M parameters), **English language
understanding only**, no safety alignment.

- 4 transformer decoder blocks
- d_model = 128, 4 attention heads, head_dim = 32
- d_ff = 512, SwiGLU activation
- RMSNorm (eps = 1e-5) before attention and before FFN, with residual connections
- RoPE rotary position encoding (base 10000)
- Causal self-attention (lower-triangular mask, standard multi-head attention)
- Tied input/output embeddings (vocab 1024 x d_model)
- Context length 2,048 (configurable)

## Confirmed base architecture

The M1 architecture follows the modern decoder-only recipe (RMSNorm pre-norm +
RoPE + SwiGLU + tied embeddings + causal MHA + AdamW with gradient clipping).
It was reviewed against current small-model design practice and confirmed as a
sound, efficient base for ~1M-parameter English CPU training:

- finite-difference gradcheck verifies every gradient path (Q/K/V/O, SwiGLU
  gate/up, embedding, tied output head);
- training loss reduces deterministically on synthetic batches;
- parameter count (~1,180,672 at vocab 1024) is independent of max_context.

Grouped-query attention was considered for KV-cache savings but rejected for
M1: at this scale standard multi-head attention is simpler, fully validated, and
sufficiently efficient on CPU. The architecture is intentionally not changed
unless a demonstrated, measured improvement appears.

## Parameter count (1,180,672)

Computed programmatically via `ModelConfig::param_count()`:

Tied embeddings: vocab × d_model = 1024 × 128 = 131,072

Per layer:
- QKV projections: 3 × d × d = 3 × 128 × 128 = 49,152
- Attention output: d × d = 16,384
- RMSNorm gain (attn): d = 128
- RMSNorm gain (ffn): d = 128
- SwiGLU FFN gate: d × d_ff = 128 × 512 = 65,536
- SwiGLU FFN up: d × d_ff = 65,536
- FFN down: d_ff × d = 65,536

Per layer total = 262,400. 4 layers = 1,049,600.
Plus tied embeddings 131,072.
Grand total = 1,180,672.

The parameter count is independent of max_context (RoPE tables are not parameters).

## Data flow

`input_ids (byte tokens) -> Embedding -> [Block x 4] -> RMSNorm -> tied output head -> logits -> cross-entropy loss`.

Autograd: pure-Rust reverse-mode engine in `src/backend/cpu/tensor.rs`. Each forward
builds graph tensors from parameter data; `backward` runs reverse topological order
and accumulates gradients into `Param.grad`; AdamW updates `Param.data`.

Gradient connections are audited and verified via finite-difference gradcheck:
- Query/key/value/attention-output projections
- SwiGLU gate and up projections
- Embedding gradients
- Final output projection (tied embedding)

## Backends

- `cpu`: the autodiff tensor engine — training and inference backend.
- `vulkan`: headless Vulkan 1.1 compute validation (`ash`) — not wired into training.
- `gles`: stub; not used.

## Extensibility

All dimensions are configurable in `ModelConfig`. Future work (not in M1):
quantization, MoE, dynamic model loading, distributed inference. M1 intentionally
does not implement these.

## Deterministic initialization

All parameters are initialized from a single `StdRng` seeded from `ModelConfig.seed`.
Each parameter receives independent random values; no two layers share identical
initialization. Same seed → identical parameters; different seeds → different parameters.
