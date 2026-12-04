# Benchmarks — PocketMind M1

All figures are measured on-device (Xiaomi Civi 3, Mali-G610 MC6, Termux),
not theoretical.

## Test suite

- 45 unit + integration tests, all passing
- `cargo test` clean
- `cargo clippy --all-targets --all-features -- -D warnings` clean
- `cargo fmt --check` clean

## Vulkan 1.1 compute validation

- Operation: `out = a * b + c`, 1024 f32 elements
- Max absolute difference vs CPU reference: ~0.0 (passed)
- Validates buffer transfer, shader compile, pipeline, dispatch,
  synchronization, readback, and numerical correctness

## Training (CPU)

Measured on tiny synthetic batches:

| Config | Steps | Loss change |
|---|---|---|
| vocab=8, ctx=8, 1 layer, 2 heads, head_dim=4 | 20 | 4.434 → 4.338 (reduces) |

Training demonstrably reduces loss on deterministic synthetic data.

## Context window

- max_context = 2,048 (default)
- Forward pass verified at 1024 and 2,048 tokens
- Parameter count independent of context window

## Parameter count

- 1,180,672 (~1.18M), computed programmatically and asserted in tests

## To do

- Measure wall-clock steps/sec, peak RAM, and (where observable) GPU
  utilization and battery/thermal indicators on a real bilingual corpus.
- Benchmark CPU vs GPU training once the GPU backend is wired into training.
