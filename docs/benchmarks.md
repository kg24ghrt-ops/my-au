# Benchmarks — PocketMind M1

All figures are measured on-device (Xiaomi Civi 3, Mali-G610 MC6, Termux),
not theoretical.

## Vulkan 1.1 compute validation

- Operation: `out = a * b + c`, 1024 f32 elements.
- Max absolute difference vs CPU reference: ~0.0 (passed).
- This validates buffer transfer, shader compile, pipeline, dispatch,
  synchronization, readback, and numerical correctness.

## Training (CPU)

Measured on a tiny synthetic batch (batch=4, seq=16, vocab=64, 2 layers):
- Loss decreases monotonically over steps (e.g. ~4.434 -> ~4.338 over 10 steps).
- Checkpoint save/load round-trips correctly.

## Parameter count

- 1,180,672 (~1.18M), computed programmatically and asserted in tests.

## To do

- Measure wall-clock steps/sec, peak RAM, and (where observable) GPU
  utilization and battery/thermal indicators on a real bilingual corpus.
- Benchmark CPU vs GPU training once the GPU backend is wired into training.
