from __future__ import annotations

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from cuda_fx_opt.fx_pass import fuse_add_layernorm
from cuda_fx_opt.models import PostLNTransformerEncoder
from cuda_fx_opt.ops import fused_add_layernorm

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required"
)


def _count_ops(gm: fx.GraphModule) -> tuple[int, int]:
    """Return (fused_op_count, remaining_layernorm_module_count)."""
    modules = dict(gm.named_modules())
    fused_count = sum(
        1
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is fused_add_layernorm
    )
    ln_count = sum(
        1
        for n in gm.graph.nodes
        if n.op == "call_module" and isinstance(modules[str(n.target)], nn.LayerNorm)
    )
    return fused_count, ln_count


# ---------------------------------------------------------------------------
# Happy paths: full transformer, add variants, dynamic shapes, state_dict
# ---------------------------------------------------------------------------


@requires_cuda
def test_post_ln_transformer_full_fusion_and_parity() -> None:
    torch.manual_seed(0)
    model = PostLNTransformerEncoder(num_layers=6, d_model=768, n_heads=12).cuda().eval()
    x = torch.randn(2, 128, 768, device="cuda")

    with torch.no_grad():
        ref = model(x)
        gm, stats = fuse_add_layernorm(model, example_inputs=x, return_stats=True)
        out = gm(x)

    assert stats.candidates == 12
    assert stats.fused == 12
    assert _count_ops(gm) == (12, 0)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

    # Original eager model and state_dict keys must remain intact
    assert list(gm.state_dict().keys()) == list(model.state_dict().keys())
    with torch.no_grad():
        torch.testing.assert_close(model(x), ref, rtol=0.0, atol=0.0)


@requires_cuda
def test_dynamic_batch_and_seq_reuse_after_trace() -> None:
    torch.manual_seed(1)
    model = PostLNTransformerEncoder(num_layers=2, d_model=128, n_heads=4).cuda().eval()
    x_trace = torch.randn(2, 32, 128, device="cuda")
    x_new = torch.randn(5, 64, 128, device="cuda")

    gm, stats = fuse_add_layernorm(model, example_inputs=x_trace, return_stats=True)
    assert stats.fused == 4

    with torch.no_grad():
        torch.testing.assert_close(gm(x_new), model(x_new), rtol=1e-4, atol=1e-4)


@requires_cuda
@pytest.mark.parametrize("variant", ["operator", "torch_pos", "torch_kw", "method"])
def test_all_supported_add_spellings_fuse(variant: str) -> None:
    class AddVariant(nn.Module):
        def __init__(self, d: int = 128) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d)

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            if variant == "operator":
                s = x + y
            elif variant == "torch_pos":
                s = torch.add(x, y)
            elif variant == "torch_kw":
                s = torch.add(input=x, other=y)
            else:
                s = x.add(y)
            return self.norm(s)

    torch.manual_seed(2)
    model = AddVariant().cuda().eval()
    x = torch.randn(2, 16, 128, device="cuda")
    y = torch.randn(2, 16, 128, device="cuda")

    gm, stats = fuse_add_layernorm(model, example_inputs=(x, y), return_stats=True)
    assert stats.candidates == 1
    assert stats.fused == 1
    assert _count_ops(gm) == (1, 0)

    with torch.no_grad():
        torch.testing.assert_close(gm(x, y), model(x, y), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Legality guards: unsafe or unsupported patterns must be skipped safely
# ---------------------------------------------------------------------------


@requires_cuda
def test_skip_multi_use_add() -> None:
    class MultiUseAdd(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d)

        def forward(
            self, x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            s = x + y
            return self.norm(s), s

    model = MultiUseAdd().cuda().eval()
    x = torch.randn(2, 16, 64, device="cuda")
    y = torch.randn(2, 16, 64, device="cuda")

    gm, stats = fuse_add_layernorm(model, example_inputs=(x, y), return_stats=True)
    assert stats.candidates == 1
    assert stats.fused == 0
    assert stats.skipped_multi_use == 1
    assert _count_ops(gm) == (0, 1)

    with torch.no_grad():
        out_norm, out_sum = gm(x, y)
        ref_norm, ref_sum = model(x, y)
        torch.testing.assert_close(out_norm, ref_norm)
        torch.testing.assert_close(out_sum, ref_sum)


@requires_cuda
def test_skip_non_affine_layernorm() -> None:
    class NonAffineLN(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d, elementwise_affine=False)

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return self.norm(x + y)

    model = NonAffineLN().cuda().eval()
    x = torch.randn(2, 16, 64, device="cuda")
    y = torch.randn(2, 16, 64, device="cuda")

    gm, stats = fuse_add_layernorm(model, example_inputs=(x, y), return_stats=True)
    assert stats.candidates == 1
    assert stats.fused == 0
    assert stats.skipped_non_affine == 1
    assert _count_ops(gm) == (0, 1)


@requires_cuda
def test_skip_multi_dim_layernorm() -> None:
    class MultiDimLN(nn.Module):
        def __init__(self, s: int = 16, d: int = 64) -> None:
            super().__init__()
            self.norm = nn.LayerNorm((s, d))

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return self.norm(x + y)

    model = MultiDimLN().cuda().eval()
    x = torch.randn(2, 16, 64, device="cuda")
    y = torch.randn(2, 16, 64, device="cuda")

    gm, stats = fuse_add_layernorm(model, example_inputs=(x, y), return_stats=True)
    assert stats.candidates == 1
    assert stats.fused == 0
    assert stats.skipped_multi_dim_norm == 1
    assert _count_ops(gm) == (0, 1)


@requires_cuda
@pytest.mark.parametrize("kind", ["alpha", "scalar", "out_kwarg"])
def test_skip_unsupported_add_semantics(kind: str) -> None:
    class UnsupportedAdd(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d)

        def forward(
            self, x: torch.Tensor, y: torch.Tensor, buf: torch.Tensor
        ) -> torch.Tensor:
            if kind == "alpha":
                s = torch.add(x, y, alpha=0.5)
            elif kind == "scalar":
                s = x + 1.0
            else:
                s = torch.add(x, y, out=buf)
            return self.norm(s)

    model = UnsupportedAdd().cuda().eval()
    x = torch.randn(2, 16, 64, device="cuda")
    y = torch.randn(2, 16, 64, device="cuda")
    buf = torch.empty_like(x)

    gm, stats = fuse_add_layernorm(model, example_inputs=(x, y, buf), return_stats=True)
    assert stats.candidates == 1
    assert stats.fused == 0
    assert stats.skipped_unsupported_add == 1
    assert _count_ops(gm) == (0, 1)


@requires_cuda
def test_skip_inplace_add() -> None:
    class InplaceAdd(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d)

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return self.norm(x.clone().add_(y))

    model = InplaceAdd().cuda().eval()
    x = torch.randn(2, 16, 64, device="cuda")
    y = torch.randn(2, 16, 64, device="cuda")

    gm, stats = fuse_add_layernorm(model, example_inputs=(x, y), return_stats=True)
    assert stats.candidates == 0
    assert stats.fused == 0
    assert _count_ops(gm) == (0, 1)


@requires_cuda
def test_skip_broadcast_add_with_shape_prop() -> None:
    class BroadcastAdd(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d)

        def forward(self, x: torch.Tensor, bias_like: torch.Tensor) -> torch.Tensor:
            return self.norm(x + bias_like)

    model = BroadcastAdd().cuda().eval()
    x = torch.randn(2, 16, 64, device="cuda")
    bias_like = torch.randn(1, 1, 64, device="cuda")

    gm, stats = fuse_add_layernorm(
        model, example_inputs=(x, bias_like), return_stats=True
    )
    assert stats.candidates == 1
    assert stats.fused == 0
    assert stats.skipped_shape_or_dtype == 1
    assert _count_ops(gm) == (0, 1)


@requires_cuda
def test_skip_fp16_with_shape_prop() -> None:
    class SimpleAddLN(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d)

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return self.norm(x + y)

    model = SimpleAddLN().cuda().half().eval()
    x = torch.randn(2, 16, 64, device="cuda", dtype=torch.float16)
    y = torch.randn(2, 16, 64, device="cuda", dtype=torch.float16)

    gm, stats = fuse_add_layernorm(model, example_inputs=(x, y), return_stats=True)
    assert stats.candidates == 1
    assert stats.fused == 0
    assert stats.skipped_shape_or_dtype == 1
    assert _count_ops(gm) == (0, 1)


def test_skip_cpu_tensors_with_shape_prop() -> None:
    class SimpleAddLN(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d)

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return self.norm(x + y)

    model = SimpleAddLN().eval()
    x = torch.randn(2, 16, 64)
    y = torch.randn(2, 16, 64)

    gm, stats = fuse_add_layernorm(model, example_inputs=(x, y), return_stats=True)
    assert stats.candidates == 1
    assert stats.fused == 0
    assert stats.skipped_shape_or_dtype == 1
    assert _count_ops(gm) == (0, 1)