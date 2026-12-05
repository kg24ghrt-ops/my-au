# Training guide — PocketMind M1

## Default configuration

- FP32 reference training
- English-only (byte-level BPE tokenizer, Latin-script corpus)
- Batch size: 4, sequence length: 128
- Learning rate: 0.0003 (AdamW)
- Weight decay: 0.01, gradient clipping: 1.0
- Backend: CPU (Vulkan validation-only)
- max_context: 2,048 (1,024 lower-memory option recommended for training)
- No safety alignment

## Running training

The `train.sh` script CPU-trains on a local UTF-8 corpus (place `.txt` files in
the data dir). Equivalent CLI is `cargo run --release -- train ...`.

```sh
./train.sh data/
POCKETMIND_EPOCHS=10 POCKETMIND_BATCH_SIZE=2 ./train.sh data/ \
    --seq-len 64 --lr 0.001
```

The training loop: zero grads → forward (embedding → 4 transformer blocks →
RMSNorm → tied output head → cross-entropy) → backward (reverse-mode autograd)
→ AdamW step with global-norm gradient clipping → record loss → checkpoint
every `checkpoint_interval` steps. Checkpoints and the tokenizer are saved and
resumable.

## CPU training memory efficiency

The pure-Rust reverse-mode autodiff engine (`src/backend/cpu/tensor.rs`,
`ops.rs`) was optimized to capture `TensorHandle` (Rc) references in backward
closures instead of cloning full input data vectors on every op. This removes
redundant full-tensor copies, which matters most at long context (attention
scores scale as seq_len²).

## REST API

A pure JSON-over-HTTP server is available behind the `rest` feature:

```sh
cargo run --release --features rest -- serve --ckpt pocketmind_m1_ckpt.bin --port 3030
```

Endpoints: `GET /health`, `GET /status`, `POST /generate`. Just REST — no
GraphQL, no gRPC, no safety alignment layer.

## Configuration validation

All configuration values are validated before model construction:

- `ModelConfig::validate()` checks vocab_size, max_context, num_layers,
  num_heads, head_dim, ffn_dim, hidden_dim (= num_heads × head_dim),
  rms_norm_eps, seed
- `TrainConfig::validate()` checks batch_size, seq_len, learning_rate,
  weight_decay, grad_clip, cpu_threads
- `use_gpu=true` is rejected (GPU training is validation-only; CPU is the
  training backend)

## Running a smoke test

```sh
cargo run --release
```

Trains 10 steps on a tiny synthetic next-token batch and prints decreasing loss,
then round-trips a checkpoint with optimizer state.

## Training loop

1. Zero parameter gradients.
2. Forward: embedding -> 4 transformer blocks -> RMSNorm -> tied output head ->
   cross-entropy over next-token targets.
3. Backward (reverse-mode autograd).
4. AdamW step with global-norm gradient clipping.
5. Record loss; checkpoint every `checkpoint_interval` steps.

## Checkpointing

- Saved as `serde_json` with `ModelConfig`, `TrainConfig`, all parameter
  data/shapes, AdamW optimizer state (m, v, t), step counter, and seed.
- `Checkpoint::from_training()` / `Checkpoint::load()`.
- `Checkpoint::apply_to_params()` restores parameter data with runtime
  validation (Result-based, not debug_assert).
- `Checkpoint::restore_optimizer()` restores AdamW state.
- A restored training session behaves consistently with an uninterrupted
  session (within floating-point tolerance).

## Resource management (mobile)

Configurable: CPU thread count, batch size, sequence length, backend selection,
checkpoint interval. Safe interruption recovery via checkpoint save/load. No
uncontrolled background workloads.

## Measuring

Report actual measured loss, throughput, memory, and (where observable) GPU
utilization / energy indicators on-device — not theoretical performance.
