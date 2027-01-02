from __future__ import annotations

import os

# Keep Triton FP fusion explicit and silence the Triton 3.9 deprecation warning.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import argparse
import csv
import gc
from dataclasses import asdict, dataclass
from pathlib import Path
import statistics
from typing import Callable

import torch

from cuda_fx_opt.fx_pass import fuse_add_layernorm
from cuda_fx_opt.models import PostLNTransformerEncoder


@dataclass(frozen=True)
class BenchConfig:
    name: str
    batch_size: int
    seq_len: int
    d_model: int
    n_heads: int
    num_layers: int

    @property
    def tokens(self) -> int:
        return self.batch_size * self.seq_len


@dataclass
class BenchResult:
    name: str
    shape: str
    layers: int
    fused_ops: int
    eager_ms: float
    fx_ms: float
    compile_ms: float
    fx_compile_ms: float
    fx_speedup: float
    compile_speedup: float
    fx_compile_speedup: float
    fx_vs_compile: float
    eager_tok_s: float
    fx_tok_s: float
    compile_tok_s: float
    fx_compile_tok_s: float
    max_diff_fx: float
    max_diff_compile: float
    max_diff_fx_compile: float


DEFAULT_CONFIGS: tuple[BenchConfig, ...] = (
    BenchConfig("small-lat", batch_size=1, seq_len=128, d_model=768, n_heads=12, num_layers=6),
    BenchConfig("bert6-b1", batch_size=1, seq_len=512, d_model=768, n_heads=12, num_layers=6),
    BenchConfig("bert6-b8", batch_size=8, seq_len=512, d_model=768, n_heads=12, num_layers=6),
    BenchConfig("wide-1024", batch_size=4, seq_len=512, d_model=1024, n_heads=16, num_layers=6),
    BenchConfig("wide-2048", batch_size=2, seq_len=512, d_model=2048, n_heads=16, num_layers=4),
)


def _mark_step_if_needed(compile_mode: str) -> None:
    if compile_mode == "reduce-overhead" and hasattr(
        torch.compiler, "cudagraph_mark_step_begin"
    ):
        torch.compiler.cudagraph_mark_step_begin()


def _benchmark_ms(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    *,
    warmup: int,
    iters: int,
    compile_mode: str = "default",
) -> float:
    """Measure median GPU latency in ms using CUDA events."""
    with torch.inference_mode():
        for _ in range(warmup):
            _mark_step_if_needed(compile_mode)
            _ = fn(x)
        torch.cuda.synchronize()

        times_ms: list[float] = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        for _ in range(iters):
            _mark_step_if_needed(compile_mode)
            start.record()
            _ = fn(x)
            end.record()
            torch.cuda.synchronize()
            times_ms.append(start.elapsed_time(end))

    return statistics.median(times_ms)


def run_config(
    cfg: BenchConfig,
    *,
    warmup: int,
    iters: int,
    compile_mode: str,
) -> BenchResult:
    torch.compiler.reset()
    torch.manual_seed(0)

    model = (
        PostLNTransformerEncoder(
            num_layers=cfg.num_layers,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
        )
        .cuda()
        .eval()
    )
    x = torch.randn(cfg.batch_size, cfg.seq_len, cfg.d_model, device="cuda")

    # Apply our FX rewrite pass outside inference_mode so ShapeProp runs cleanly.
    gm, stats = fuse_add_layernorm(model, example_inputs=x, return_stats=True)
    expected_fusions = 2 * cfg.num_layers
    if stats.fused != expected_fusions:
        raise RuntimeError(
            f"Expected {expected_fusions} fusions for {cfg.name}, got {stats.fused}"
        )

    compiled_eager = torch.compile(model, fullgraph=True, mode=compile_mode)
    compiled_fx = torch.compile(gm, fullgraph=True, mode=compile_mode)

    # Trigger compilation + verify numerical parity against eager baseline.
    with torch.inference_mode():
        y_eager = model(x).clone()
        y_fx = gm(x).clone()

        _mark_step_if_needed(compile_mode)
        y_compile = compiled_eager(x).clone()

        _mark_step_if_needed(compile_mode)
        y_fx_compile = compiled_fx(x).clone()

    torch.testing.assert_close(y_fx, y_eager, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(y_compile, y_eager, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(y_fx_compile, y_eager, rtol=1e-4, atol=1e-4)

    max_diff_fx = (y_fx - y_eager).abs().max().item()
    max_diff_compile = (y_compile - y_eager).abs().max().item()
    max_diff_fx_compile = (y_fx_compile - y_eager).abs().max().item()

    # Release verification outputs before timing.
    del y_eager, y_fx, y_compile, y_fx_compile

    eager_ms = _benchmark_ms(model, x, warmup=warmup, iters=iters)
    fx_ms = _benchmark_ms(gm, x, warmup=warmup, iters=iters)
    compile_ms = _benchmark_ms(
        compiled_eager, x, warmup=warmup, iters=iters, compile_mode=compile_mode
    )
    fx_compile_ms = _benchmark_ms(
        compiled_fx, x, warmup=warmup, iters=iters, compile_mode=compile_mode
    )

    tokens = float(cfg.tokens)
    res = BenchResult(
        name=cfg.name,
        shape=f"({cfg.batch_size}, {cfg.seq_len}, {cfg.d_model})",
        layers=cfg.num_layers,
        fused_ops=stats.fused,
        eager_ms=eager_ms,
        fx_ms=fx_ms,
        compile_ms=compile_ms,
        fx_compile_ms=fx_compile_ms,
        fx_speedup=eager_ms / fx_ms,
        compile_speedup=eager_ms / compile_ms,
        fx_compile_speedup=eager_ms / fx_compile_ms,
        fx_vs_compile=compile_ms / fx_compile_ms,
        eager_tok_s=tokens / (eager_ms * 1e-3),
        fx_tok_s=tokens / (fx_ms * 1e-3),
        compile_tok_s=tokens / (compile_ms * 1e-3),
        fx_compile_tok_s=tokens / (fx_compile_ms * 1e-3),
        max_diff_fx=max_diff_fx,
        max_diff_compile=max_diff_compile,
        max_diff_fx_compile=max_diff_fx_compile,
    )

    # Free models and Dynamo state before moving to the next shape.
    del model, gm, compiled_eager, compiled_fx, x
    torch.compiler.reset()
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _print_table(results: list[BenchResult], compile_mode: str) -> None:
    gpu_name = torch.cuda.get_device_name(0)
    print(f"\nGPU: {gpu_name} | PyTorch {torch.__version__} | compile mode: {compile_mode}")
    header = (
        f"{'Config':<11} {'Shape':<16} {'L':>2} | "
        f"{'Eager(ms)':>9} {'FX(ms)':>8} {'Comp(ms)':>9} {'FX+C(ms)':>9} | "
        f"{'FX/Eag':>7} {'C/Eag':>7} {'FX+C/Eag':>8} {'FX+C/C':>7} | "
        f"{'MaxDiff':>8}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        worst_diff = max(r.max_diff_fx, r.max_diff_compile, r.max_diff_fx_compile)
        print(
            f"{r.name:<11} {r.shape:<16} {r.layers:>2} | "
            f"{r.eager_ms:>9.3f} {r.fx_ms:>8.3f} {r.compile_ms:>9.3f} {r.fx_compile_ms:>9.3f} | "
            f"{r.fx_speedup:>6.2f}x {r.compile_speedup:>6.2f}x {r.fx_compile_speedup:>7.2f}x "
            f"{r.fx_vs_compile:>6.2f}x | {worst_diff:>8.2e}"
        )
    print("-" * len(header))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="4-way Post-LN Transformer inference benchmark"
    )
    parser.add_argument("--warmup", type=int, default=15, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=50, help="Timed iterations")
    parser.add_argument(
        "--compile-mode",
        type=str,
        default="default",
        choices=("default", "reduce-overhead", "max-autotune-no-cudagraphs"),
        help="torch.compile mode",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional path to save benchmark results as CSV",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required to run end-to-end benchmarks.")

    results: list[BenchResult] = []
    for cfg in DEFAULT_CONFIGS:
        print(f"Running {cfg.name} ({cfg.batch_size}, {cfg.seq_len}, {cfg.d_model}) x {cfg.num_layers}L...")
        results.append(
            run_config(
                cfg,
                warmup=args.warmup,
                iters=args.iters,
                compile_mode=args.compile_mode,
            )
        )

    _print_table(results, args.compile_mode)

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
            writer.writeheader()
            for r in results:
                writer.writerow(asdict(r))
        print(f"Saved CSV to {args.csv}")


if __name__ == "__main__":
    main()