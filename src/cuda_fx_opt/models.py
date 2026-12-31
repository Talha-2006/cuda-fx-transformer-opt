from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """FX-traceable multi-head self-attention using PyTorch SDPA."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        is_causal: bool = False,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})."
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout
        self.is_causal = is_causal

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, S, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        dropout_p = self.dropout_p if self.training else 0.0
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=dropout_p,
            is_causal=self.is_causal,
        )
        attn = attn.transpose(1, 2).reshape(batch_size, seq_len, self.d_model)
        return self.out_proj(attn)


class PostLNTransformerBlock(nn.Module):
    """Post-LN encoder block exposing two LayerNorm(x + sublayer(x)) targets."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int | None = None,
        dropout: float = 0.0,
        norm_eps: float = 1e-5,
        is_causal: bool = False,
    ) -> None:
        super().__init__()
        ff_dim = 4 * d_model if d_ff is None else d_ff

        self.attn = MultiHeadSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            is_causal=is_causal,
        )
        self.norm1 = nn.LayerNorm(d_model, eps=norm_eps)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model, eps=norm_eps)

        self.resid_dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.attn(x)
        if self.resid_dropout is not None:
            attn_out = self.resid_dropout(attn_out)
        x = self.norm1(x + attn_out)

        ffn_out = self.ffn(x)
        if self.resid_dropout is not None:
            ffn_out = self.resid_dropout(ffn_out)
        x = self.norm2(x + ffn_out)
        return x


class PostLNTransformerEncoder(nn.Module):
    """Stack of Post-LN Transformer encoder blocks for FX fusion benchmarks."""

    def __init__(
        self,
        num_layers: int = 6,
        d_model: int = 768,
        n_heads: int = 12,
        d_ff: int | None = None,
        dropout: float = 0.0,
        norm_eps: float = 1e-5,
        is_causal: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.layers = nn.ModuleList(
            [
                PostLNTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    norm_eps=norm_eps,
                    is_causal=is_causal,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x