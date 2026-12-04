# Training guide — PocketMind M1

## Default configuration

- FP32 reference training
- Batch size: 4, sequence length: 128
- Learning rate: 0.0003 (AdamW)
- Weight decay: 0.01, gradient clipping: 1.0
- Backend: CPU (Vulkan validation-only)

## Running a smoke test

```sh
cargo run --release
```

Trains 10 steps on a tiny synthetic next-token batch and prints decreasing loss,
then round-trips a checkpoint.

## Training loop

1. Zero parameter gradients.
2. Forward: embedding -> 4 transformer blocks -> RMSNorm -> tied output head ->
   cross-entropy over next-token targets.
3. Backward (reverse-mode autograd).
4. AdamW step with global-norm gradient clipping.
5. Record loss; checkpoint every `checkpoint_interval` steps.

## Checkpointing

- Saved as `serde_json` with `ModelConfig` + all parameter data/shapes.
- `Checkpoint::save` / `Checkpoint::load`.
- Reload applies parameter data back into the model.

## Resource management (mobile)

Configurable: CPU thread count, batch size, sequence length, backend selection,
checkpoint interval. Safe interruption recovery via checkpoint save/load. No
uncontrolled background workloads.

## Measuring

Report actual measured loss, throughput, memory, and (where observable) GPU
utilization / energy indicators on-device — not theoretical performance.
