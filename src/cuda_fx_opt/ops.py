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
    return torch.empty_like(x)


def fused_add_layernorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    return torch.ops.cuda_fx_opt.fused_add_layernorm(x, residual, weight, bias, eps)