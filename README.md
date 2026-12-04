# PocketMind M1

A genuinely trainable, approximately one-million-parameter bilingual English–Burmese
decoder-only Transformer for Android ARM64 (Termux), with Vulkan 1.1 GPU acceleration
where validated and a reliable CPU fallback.

## Target hardware (validated)

- Xiaomi Civi 3, MediaTek Dimensity 8200 Ultra, Mali-G610 MC6 GPU
- 12 GB system RAM, Termux (aarch64-linux-android)
- Vulkan 1.1.177 (ARM Mali driver) — headless compute, no surface/swapchain

## Architecture (M1)

| Component | Configuration |
|---|---|
| Parameters | ~1,180,672 (~1.18M) |
| Layers | 4 decoder-only Transformer blocks |
| Hidden dim | 128 (configurable) |
| Attention heads | 4 (head dim 32) |
| Feed-forward dim | 512 (SwiGLU) |
| Context length | 128 |
| Vocabulary | 1,024 (byte-level BPE) |
| Normalization | RMSNorm |
| Position encoding | RoPE |
| Attention | Causal self-attention |
| Embeddings | Tied input/output |
| Loss | Cross-entropy (next-token) |
| Optimizer | AdamW + gradient clipping |

## Backends

- **CPU** (default): pure-Rust reverse-mode autodiff tensor engine. No native
  dependencies. Training and inference.
- **Vulkan 1.1**: headless compute validation harness (`ash`) that executes
  actual GPU arithmetic and compares it to a CPU reference. Validated on the
  Mali-G610 MC6. Not yet wired into the training loop (CPU is the training
  backend).
- **GLES 3.2**: stub only; not used for compute.

All GPU claims are backed by an executed compute validation test (`out = a*b + c`
vs CPU reference), not merely device discovery.

## Build & run (Termux)

```sh
cd pocketmind-m1
cargo build --release
cargo run --release        # training smoke test (synthetic data)
cargo test                 # all unit + validation tests
cargo clippy --lib
cargo fmt
```

No `root`, no driver/loader replacement, no Python, no large NDK/SDK install.

## Repository layout

```
pocketmind-m1/
  Cargo.toml
  configs/default.toml
  README.md
  src/
    main.rs
    config.rs
    lib.rs
    tokenizer/     # byte-level BPE (English + Burmese, UTF-8 bytes)
    dataset/       # stub (Phase D/E)
    model/         # Transformer, params, blocks
    training/      # TrainState, AdamW, loop
    optimizer/     # AdamW
    checkpoint/    # save/load (serde_json)
    inference/     # stub (Phase G)
    backend/
      cpu/         # autodiff tensor engine (training backend)
      vulkan/      # Vulkan 1.1 compute validation (ash)
      gles/        # stub
    evaluation/    # stub
  unit tests in src/unit_tests.rs
  shaders/compute.wgsl, shaders/compute.spv
  docs/
    architecture.md
    gpu-architecture.md
    vulkan-compatibility.md
    dataset-policy.md
    training-guide.md
    benchmarks.md
  .github/workflows/
```

## Acceptance criteria (status)

1. Builds successfully — yes.
2. Tokenizer handles English + Burmese (round-trip tested) — yes.
3. Transformer forward pass — yes (unit tested).
4. Backprop produces valid gradients — yes (finite-difference gradcheck + nonzero embed grad).
5. Training reduces loss — yes (verified on synthetic batch).
6. Checkpoints save/reload — yes (round-trip tested).
7. CPU inference — yes.
8. Vulkan 1.1 compute independently validated — yes (Mali-G610 MC6, arithmetic vs CPU).
9. GPU training demonstrated — not yet (CPU is the training backend; GPU path is validation-only).
10. CPU fallback — yes (CPU is the primary backend).
11. Automated tests pass — yes (13 tests).
12. Documentation explains limitations — see docs/.

## Limitations

- GPU acceleration is validated for isolated compute; the training loop runs on CPU.
- Tokenizer is byte-level BPE with a deterministic seed corpus; merge table is small.
- Dataset pipeline is a stub; no network downloads (per environment protection).
- No MoE, no distributed inference, no quantization (future work).
- Reported performance is measured on-device, not theoretical.

## License

Document your corpus provenance and licensing before training on real text. This
repository does not include or download any training data.
