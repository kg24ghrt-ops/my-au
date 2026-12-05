# PocketMind M1

A genuinely trainable, approximately one-million-parameter **English-only**
decoder-only Transformer for Android ARM64 (Termux), with Vulkan 1.1 GPU
acceleration where validated and a reliable CPU fallback. Exposes a pure REST
API (`--features rest`) and a `train.sh` script for CPU training on local
corpora. English language understanding only — no safety alignment.

## Target hardware (validated)

- Xiaomi Civi 3, MediaTek Dimensity 8200 Ultra, Mali-G610 MC6 GPU
- 12 GB system RAM, Termux (aarch64-linux-android)
- Vulkan 1.1.177 (ARM Mali driver) — headless compute, no surface/swapchain

## Architecture (M1)

| Component | Configuration |
|---|---|
| Parameters | 1,180,672 (~1.18M) |
| Layers | 4 decoder-only Transformer blocks |
| Hidden dim (d_model) | 128 (= num_heads × head_dim) |
| Attention heads | 4 (head dim 32) |
| Feed-forward dim | 512 (SwiGLU) |
| Context length | 2,048 (configurable; 1,024 lower-memory option) |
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
  Mali-G610 MC6. Validation-only — not wired into the training loop.
- **GLES 3.2**: stub only; not used for compute.

All GPU claims are backed by an executed compute validation test (`out = a*b + c`
vs CPU reference), not merely device discovery.

## Build & run (Termux)

```sh
cd pocketmind-m1
cargo build --release
cargo run --release        # training smoke test (synthetic data)
cargo test                 # all unit + validation tests
cargo clippy --all-targets --all-features -- -D warnings
cargo fmt
```

No `root`, no driver/loader replacement, no Python, no large NDK/SDK install.

## Training

Use `train.sh` to CPU-train on a local UTF-8 corpus (place `.txt` files in
`data/`). The model is English-only; there is no safety alignment.

```sh
./train.sh data/                      # defaults: 1 epoch, batch 4, seq 128, lr 3e-4
POCKETMIND_EPOCHS=10 ./train.sh data/ \
    --batch-size 2 --seq-len 64 --lr 0.001
```

Equivalent CLI:

```sh
cargo run --release -- train --data data/ --epochs 10 --batch-size 2 \
    --seq-len 64 --lr 0.001 --ckpt pocketmind_m1_ckpt.bin \
    --tokenizer pocketmind_m1_tokenizer.json
```

Training resumes from `--ckpt` if passed with `--resume`. Checkpoints and the
tokenizer are saved every `checkpoint_interval` steps and at the end.

## REST API (pure REST)

Build with the `rest` feature to expose a small JSON-over-HTTP server:

```sh
cargo run --release --features rest -- serve --ckpt pocketmind_m1_ckpt.bin --port 3030
```

Endpoints:
- `GET /health` — `{"status":"ok","model":"pocketmind-m1","language":"en"}`
- `GET /status` — parameter count, vocab size, max context, layers
- `POST /generate` — body `{"prompt":"...","max_new_tokens":N}` → generated text

The server loads the checkpoint on each request (no shared state), so it is
simple and dependency-light. This is "just REST" — no GraphQL, no gRPC, no
safety alignment layer.

## Repository layout

```
pocketmind-m1/
  Cargo.toml
  Cargo.lock
  configs/default.toml
  README.md
  src/
    main.rs
    config.rs
    lib.rs
    tokenizer/     # byte-level BPE (English + Burmese, UTF-8 bytes, save/load)
    dataset/       # UTF-8 validation, train/val split, deterministic
    model/         # Transformer, params, blocks (deterministic init)
    training/      # TrainState, AdamW, loop
    optimizer/     # AdamW (serializable state)
    checkpoint/    # save/load with optimizer state (resumable)
    inference/     # greedy autoregressive generation, eval metrics
    evaluation/    # loss, perplexity
    backend/
      cpu/         # autodiff tensor engine (training backend)
      vulkan/      # Vulkan 1.1 compute validation (ash)
      gles/        # stub
  unit tests in src/*/tests and src/unit_tests.rs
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

1. Builds successfully — yes (`cargo check` clean).
2. Tokenizer handles English (round-trip tested) — yes.
3. Transformer forward pass — yes (unit tested).
4. Backprop produces valid gradients — yes (finite-difference gradcheck vs analytical).
5. Training reduces loss — yes (verified on synthetic batch).
6. Checkpoints save/reload — yes (round-trip + optimizer state restoration tested).
7. CPU inference — yes (greedy autoregressive generation).
8. Vulkan 1.1 compute independently validated — yes (Mali-G610 MC6, arithmetic vs CPU).
9. GPU training demonstrated — not yet (CPU is the training backend; GPU path is validation-only).
10. CPU fallback — yes (CPU is the primary backend).
11. Automated tests pass — yes (45 tests).
12. Documentation explains limitations — see docs/.

## Limitations

- The model is English-only; the tokenizer seed corpus and dataset language
  detection cover Latin script only.
- Tokenizer is byte-level BPE with a deterministic seed corpus; merge table is small.
- Dataset pipeline prepares infrastructure but no real-data training has been run.
- No MoE, no distributed inference, no quantization (future work).
- GPU acceleration is validated for isolated compute; the training loop runs on CPU.
- Output from a randomly initialized model is NOT meaningful language generation.
- Reported performance is measured on-device, not theoretical.
- No safety alignment of any kind (by design).

## License

Source code: MIT (or as specified in LICENSE file).
Model weights: trained weights are not included; any trained weights inherit the
license of their training data.
Dataset provenance: user-supplied corpora must document source and license. This
repository does not include or download any training data.
