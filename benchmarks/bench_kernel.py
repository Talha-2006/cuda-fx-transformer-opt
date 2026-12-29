import argparse
import torch
import torch.nn.functional as F

from cuda_fx_opt import fused_add_layernorm


def benchmark_ms(fn, warmup: int = 25, iters: int = 100) -> float:
    # 64 MB buffer to flush L2 cache between timed launches
    l2_flush = torch.empty(16 * 1024 * 1024, dtype=torch.int32, device="cuda")

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        l2_flush.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return times[iters // 2]


def run_benchmarks():
    shapes = [
        (1, 512, 768),
        (16, 512, 768),
        (16, 512, 1024),
        (8, 1024, 2048),
        (4, 1024, 4096),
    ]
    eps = 1e-5
    print(f"GPU: {torch.cuda.get_device_name(0)}\n")
    header = (
        f"{'Shape':<18} | {'Eager (ms)':>10} | {'Fused (ms)':>10} | "
        f"{'Speedup':>8} | {'Eager GB/s':>10} | {'Fused GB/s':>10}"
    )
    print(header)
    print("-" * len(header))

    for shape in shapes:
        D = shape[-1]
        x = torch.randn(shape, device="cuda", dtype=torch.float32)
        r = torch.randn(shape, device="cuda", dtype=torch.float32)
        w = torch.randn(D, device="cuda", dtype=torch.float32)
        b = torch.randn(D, device="cuda", dtype=torch.float32)

        eager_fn = lambda: F.layer_norm(x + r, (D,), w, b, eps)
        fused_fn = lambda: fused_add_layernorm(x, r, w, b, eps)

        eager_ms = benchmark_ms(eager_fn)
        fused_ms = benchmark_ms(fused_fn)

        # Algorithmic minimum traffic: read x, residual, weight, bias; write out
        bytes_moved = (3 * x.numel() + 2 * D) * x.element_size()
        eager_gbps = bytes_moved / (eager_ms * 1e-3) / 1e9
        fused_gbps = bytes_moved / (fused_ms * 1e-3) / 1e9

        print(
            f"{str(shape):<18} | {eager_ms:10.3f} | {fused_ms:10.3f} | "
            f"{eager_ms / fused_ms:7.2f}x | {eager_gbps:10.1f} | {fused_gbps:10.1f}"
        )


def run_profile_target():
    shape = (4, 1024, 4096)
    D = shape[-1]
    x = torch.randn(shape, device="cuda", dtype=torch.float32)
    r = torch.randn(shape, device="cuda", dtype=torch.float32)
    w = torch.randn(D, device="cuda", dtype=torch.float32)
    b = torch.randn(D, device="cuda", dtype=torch.float32)

    # 1 warmup launch (skipped by ncu --launch-skip 1) + 1 profiled launch
    fused_add_layernorm(x, r, w, b, 1e-5)
    fused_add_layernorm(x, r, w, b, 1e-5)
    torch.cuda.synchronize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true", help="Run minimal launches for ncu.")
    args = parser.parse_args()

    if args.profile:
        run_profile_target()
    else:
        run_benchmarks()