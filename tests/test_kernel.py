import pytest
import torch
import torch.nn.functional as F

from cuda_fx_opt import fused_add_layernorm


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 1),
        (2, 7, 127),
        (4, 16, 255),
        (4, 16, 256),
        (4, 16, 300),
        (1, 512, 768),
        (16, 128, 1024),
        (4, 256, 4096),
        (32, 768),  # 2D input
    ],
)
def test_fused_add_layernorm_matches_pytorch(shape):
    torch.manual_seed(0)
    D = shape[-1]
    x = torch.randn(shape, device="cuda", dtype=torch.float32)
    residual = torch.randn(shape, device="cuda", dtype=torch.float32)
    weight = torch.randn(D, device="cuda", dtype=torch.float32)
    bias = torch.randn(D, device="cuda", dtype=torch.float32)
    eps = 1e-5

    expected = F.layer_norm(x + residual, (D,), weight, bias, eps)
    actual = fused_add_layernorm(x, residual, weight, bias, eps)

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)