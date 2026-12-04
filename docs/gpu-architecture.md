# GPU architecture — PocketMind M1

## Target device (validated)

Xiaomi Civi 3, MediaTek Dimensity 8200 Ultra, Mali-G610 MC6, 12 GB RAM, Termux.

## Vulkan 1.1 (GPU compute target)

- Minimum API: Vulkan 1.1 (not 1.2/1.3).
- Detected at runtime: `Mali-G610 MC6`, API 1.1.177.
- Headless compute: instance + physical device + compute queue family; no
  surface, swapchain, or window system required.
- Core 1.1 only; no device extensions required.
- Validation: element-wise `out = a * b + c` executed on the GPU via a compute
  pipeline (storage buffers, descriptor set, dispatch, queue submit, wait idle,
  readback) and compared against a CPU reference. Max diff ~0.0.

## GLES 3.2

- Stub only (`src/backend/gles/mod.rs`). Not used for compute.
- GLES 3.2 is not assumed to provide general-purpose compute shaders equivalent
  to Vulkan compute; Vulkan and GLES are independent backend targets.

## Backend selection

Runtime enum `Backend { Cpu, Vulkan }`; default `Cpu`. The training loop runs on
CPU. Vulkan is validation-only in M1.

## What is NOT claimed

- GPU training is NOT demonstrated (validation-only).
- Device discovery alone is NOT treated as working GPU support.
