# Transformer Inference Optimization with CUDA and PyTorch FX

> **Status:** Project scaffold initialized; implementation not started yet.

## Overview

This project focuses on GPU performance engineering for transformer inference by fusing residual addition and LayerNorm (`y = LayerNorm(x + residual)`) into a custom CUDA C++ kernel, iteratively profiling and tuning the kernel with Nsight Compute (`ncu`), and automatically injecting the fused operator into PyTorch transformer models via a PyTorch FX graph rewrite pass.

## Roadmap

- [ ] Phase 1: Baseline fused CUDA C++ kernel (FP32, one block per row) + PyTorch correctness test suite
- [ ] Phase 2: `ncu` profiling & iterative kernel tuning (vectorized loads, warp shuffles, Welford's algorithm, block-size sweeps)
- [ ] Phase 3: PyTorch FX pattern-matching & legality-checked graph rewrite pass
- [ ] Phase 4: 4-way inference benchmarks (Eager, Optimized Eager, `torch.compile`, Optimized + `torch.compile`)

## Repository Layout

```text
cuda-fx-transformer-opt/
├── .gitignore
├── README.md
├── requirements.txt
├── setup.py
├── csrc/
│   ├── bindings.cpp
│   └── fused_add_layernorm.cu
├── src/
│   └── cuda_fx_opt/
│       ├── __init__.py
│       ├── fx_pass.py
│       ├── models.py
│       └── ops.py
├── tests/
│   ├── test_fx_pass.py
│   └── test_kernel.py
├── benchmarks/
│   ├── bench_kernel.py
│   └── bench_model.py
└── profiles/
    └── .gitkeep
```
