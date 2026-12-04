# Vulkan compatibility — PocketMind M1

## Device requirement

- Minimum: Vulkan 1.1.
- The code explicitly requests `api_version = VK_API_VERSION_1_1` and selects the
  first physical device reporting `api_version >= VK_API_VERSION_1_1`.
- It does NOT require Vulkan 1.2 or 1.3 features, and does not enable any
  device extensions.

## What is validated (on-device, Xiaomi Civi 3 / Mali-G610 MC6)

1. Vulkan instance creation (1.1).
2. Physical device enumeration and 1.1+ selection.
3. Compute queue family discovery.
4. Logical device creation.
5. Buffer allocation + host-visible/coherent memory.
6. Host-to-device transfers (mapped memory).
7. Shader module creation from SPIR-V (compiled from WGSL via `naga`).
8. Compute pipeline creation + descriptor set layout / pool / sets.
9. Command buffer recording + compute dispatch + queue submit.
10. Synchronization: `queue_wait_idle`.
11. Readback: device-to-host mapped memory.
12. Numerical comparison against CPU reference (`out = a*b + c`).
13. Graceful CPU fallback: if Vulkan init fails, the CPU backend continues.

## Not required / not used

- No surface, swapchain, present queue.
- No `VK_KHR_swapchain`, no WSI extensions.
- No Vulkan 1.2/1.3 features (dynamic rendering, buffer device address, etc.).
