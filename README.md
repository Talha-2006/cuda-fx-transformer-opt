# Transformer Inference Optimization with CUDA and PyTorch FX

> **Status:** Phases 1 and 2 complete — FP32 fused `Add + LayerNorm` CUDA kernel reaches ~92% DRAM bandwidth saturation (~305 GB/s effective bandwidth, up to **2.00x** speedup over eager PyTorch on an RTX 2060). Next up: Phase 3 PyTorch FX graph rewrite pass.

## Overview

This project focuses on GPU performance engineering for transformer inference by fusing residual addition and LayerNorm (`y = LayerNorm(x + residual)`) into a custom CUDA C++ kernel, iteratively profiling and tuning the kernel with Nsight Compute (`ncu`), and automatically injecting the fused operator into PyTorch transformer models via a PyTorch FX graph rewrite pass.

Eager PyTorch executes `add` and `LayerNorm` as separate kernels, writing and re-reading the intermediate residual sum across off-chip DRAM (`5ND` memory traffic). Fusing both operations into a single pass with on-chip caching lowers memory traffic to the theoretical `3ND` minimum (`x` + `residual` read once, `out` written once).

## Roadmap

- [x] **Phase 1:** Baseline fused CUDA C++ kernel (`fused_add_layernorm_naive_kernel`, FP32, one 256-thread block per row) + `TORCH_LIBRARY` bindings + PyTorch correctness test suite (`tests/test_kernel.py`)
- [x] **Phase 2:** `ncu` profiling & V2 kernel optimization (`fused_add_layernorm_v2_kernel`) — single-pass Welford + Chan merge, warp shuffles (`__shfl_down_sync`), 128-bit `float4` vectorization, shared-memory caching, and 64 KB Turing shared-memory carveout
- [ ] **Phase 3:** PyTorch FX pattern-matching & legality-checked graph rewrite pass (`fx_pass.py`)
- [ ] **Phase 4:** 4-way end-to-end transformer benchmarks (Eager, FX-Fused Eager, `torch.compile`, FX-Fused + `torch.compile`)

## Kernel Design & Optimization Summary

### V1 (Baseline) — Diagnosing the Cache Cliff
The naive V1 kernel assigned one 256-thread block per token row and performed three passes over each row (mean, variance, normalize) using a shared-memory tree reduction (16 `__syncthreads()` barriers). While fast on smaller hidden sizes that fit in L2, Nsight Compute revealed severe cache thrashing at `D = 4096`: L1/L2 hit rates collapsed (`12.97%` / `24.62%`), forcing ~`467 MB` of off-chip DRAM traffic (`7ND`) vs. the `201.36 MB` (`3ND`) theoretical minimum—running slower than eager PyTorch despite `90.14%` DRAM throughput and `98.12%` occupancy.

### V2 (Optimized) — Reaching the `3ND` Memory Bandwidth Floor
`csrc/fused_add_layernorm.cu` eliminates redundant VRAM passes and barrier overhead through five targeted changes:

1. **Single-Pass Welford + Chan Parallel Merge:** Computes numerically stable mean and variance in one pass per thread (`welford_update`), merging partial thread/warp states via Chan's formula (`welford_combine`).
2. **On-Chip Shared-Memory Caching:** Caches `x + residual` in dynamic shared memory during Pass 1 (for `D <= 11264`, 44 KB cap) so Pass 2 normalizes without re-reading inputs from DRAM.
3. **64 KB Shared-Memory Carveout:** Configures `cudaSharedmemCarveoutMaxShared` on Turing (64 KB shared / 32 KB L1) so `D = 4096` (`~16.5 KB`/block) fits 3 concurrent blocks/SM (`75%` theoretical occupancy) instead of dropping to 1 block/SM.
4. **Warp-Shuffle Reductions:** Replaces the shared-memory reduction tree with `__shfl_down_sync`, cutting block synchronization from 16 `__syncthreads()` barriers down to 2.
5. **Compile-Time Dispatched `float4` Vectorization:** Uses templated `if constexpr` dispatch (`<UseVec4, UseSmemCache>`) to emit 128-bit `float4` loads/stores when `D % 4 == 0` and pointers are 16-byte aligned, with a safe scalar/non-cached fallback for arbitrary shapes.

## Benchmarks (FP32 — NVIDIA GeForce RTX 2060)

Measured via `benchmarks/bench_kernel.py` on an NVIDIA GeForce RTX 2060 (Turing, CC 7.5, 30 SMs, 336 GB/s peak GDDR6 bandwidth, 3 MB L2 cache). Effective GB/s is computed against the minimum algorithmic transfer (`3ND + 2D` FP32 elements).

| Shape `(B, S, D)` | Eager (ms) | V1 Naive (ms) | V2 Fused (ms) | V2 vs. V1 | V2 vs. Eager | Eager GB/s | V2 Effective GB/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(1, 512, 768)` | 0.037 | 0.037 | **0.023** | 1.61x | **1.58x** | 129.0 | **203.9** |
| `(16, 512, 768)` | 0.438 | 0.449 | **0.249** | 1.80x | **1.76x** | 172.2 | **303.0** |
| `(16, 512, 1024)` | 0.561 | 0.335 | **0.330** | 1.02x | **1.70x** | 179.4 | **305.1** |
| `(8, 1024, 2048)` | 1.294 | 0.815 | **0.659** | 1.24x | **1.96x** | 155.6 | **305.3** |
| `(4, 1024, 4096)` | 1.321 | 1.552 | **0.660** | **2.35x** | **2.00x** | 152.4 | **305.1** |

### Nsight Compute (`ncu`) Profile — `(4, 1024, 4096)`

| Metric | V1 Naive | V2 Optimized | Takeaway |
| :--- | :---: | :---: | :--- |
| **Duration** | 1.55 ms | **656.06 µs** | **2.36x faster** |
| **DRAM Throughput** | 90.14% (301.39 GB/s) | **92.07% (307.44 GB/s)** | Saturated GDDR6 bus |
| **Est. DRAM Bytes Moved** | ~467 MB (`7ND`) | **~201.7 MB (`3ND`)** | Matches `201.36 MB` floor (~99.8% byte efficiency) |
| **Compute (SM) Throughput** | 15.35% | 16.47% | Expected ceiling (~1 FLOP/byte arithmetic intensity) |
| **L1 / L2 Hit Rate** | 12.97% / 24.62% | 0.72% / **59.69%** | Cold streaming reads once; `gamma`/`beta` stay hot in L2 |
| **Registers / Thread** | 44 (0 spills) | 62 (0 spills) | Zero local/shared memory spilling |
| **Shared Memory / Block** | 1.02 KB (32 KB config) | 16.38 KB dyn + 112 B static (64 KB config) | 3 blocks/SM via `MaxShared` carveout |
| **Achieved Occupancy** | 98.12% | 71.54% (75% theoretical) | Lower occupancy traded for SRAM caching yields 2.36x win |

## Build, Test & Profile

```bash
# Build and install editable C++/CUDA extension
pip install -e . --no-build-isolation

# Run numerical correctness suite (9 test cases including odd/small hidden dimensions)
pytest -v tests/test_kernel.py

# Run kernel latency & effective bandwidth benchmarks
python benchmarks/bench_kernel.py

# Profile the V2 kernel with Nsight Compute on (4, 1024, 4096)
ncu --kernel-name "regex:.*fused_add_layernorm.*" --launch-skip 1 --launch-count 1 \
    --section SpeedOfLight --section LaunchStats --section Occupancy --section MemoryWorkloadAnalysis \
    python benchmarks/bench_kernel.py --profile