import torch

from . import _C  # noqa: F401 - loads TORCH_LIBRARY registration

@torch.library.register_fake("cuda_fx_opt::fused_add_layernorm")
def _fused_add_layernorm_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    torch._check(
        x.shape == residual.shape,
        lambda: f"Expected matching shapes, got {x.shape} and {residual.shape}",
    )
    torch._check(
        x.dtype == torch.float32 and residual.dtype == torch.float32,
        lambda: f"Expected float32 inputs, got {x.dtype} and {residual.dtype}",
    )
    torch._check(
        weight.ndim == 1 and bias.ndim == 1,
        lambda: "Expected 1D weight and bias tensors",
    )
    torch._check(
        x.shape[-1] == weight.shape[0] == bias.shape[0],
        lambda: "Last dimension of x must match weight and bias length",
    )
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)

@torch.library.register_fake("cuda_fx_opt::fused_add_layernorm")
def _fused_add_layernorm_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    return torch.empty_like(x)


def fused_add_layernorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    return torch.ops.cuda_fx_opt.fused_add_layernorm(x, residual, weight, bias, eps)