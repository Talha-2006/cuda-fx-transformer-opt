from __future__ import annotations
from typing import Any, Literal, overload

from dataclasses import dataclass
import operator
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
from torch.fx.passes.shape_prop import ShapeProp, TensorMetadata

from .ops import fused_add_layernorm


@dataclass
class FusionStats:
    """Counters describing what the FX Add+LayerNorm fusion pass did."""

    candidates: int = 0
    fused: int = 0
    skipped_multi_use: int = 0
    skipped_non_affine: int = 0
    skipped_multi_dim_norm: int = 0
    skipped_unsupported_add: int = 0
    skipped_shape_or_dtype: int = 0


def _is_add_node(node: fx.Node) -> bool:
    """Match out-of-place tensor addition (rejecting in-place iadd / add_)."""
    if node.op == "call_function" and node.target in (operator.add, torch.add):
        return True
    if node.op == "call_method" and node.target == "add":
        return True
    return False


def _extract_add_operands(node: fx.Node) -> tuple[fx.Node, fx.Node] | None:
    """Return (lhs, rhs) FX nodes if addition is unit-scaled and tensor-tensor."""
    kwargs = node.kwargs

    # Reject out= buffer writes (aliasing / mutation semantics)
    if kwargs.get("out") is not None:
        return None

    # Reject scaled additions like torch.add(x, y, alpha=0.5)
    alpha = kwargs.get("alpha", 1)
    if not isinstance(alpha, (int, float)) or alpha != 1:
        return None

    if len(node.args) >= 2:
        lhs, rhs = node.args[0], node.args[1]
    elif len(node.args) == 1 and "other" in kwargs:
        lhs, rhs = node.args[0], kwargs["other"]
    elif len(node.args) == 0 and "input" in kwargs and "other" in kwargs:
        lhs, rhs = kwargs["input"], kwargs["other"]
    else:
        return None

    # Reject scalar adds like (x + 1.0) where one operand is a constant
    if not isinstance(lhs, fx.Node) or not isinstance(rhs, fx.Node):
        return None

    return lhs, rhs


def _check_tensor_meta(
    lhs: fx.Node,
    rhs: fx.Node,
    ln_module: nn.LayerNorm,
) -> bool:
    """Verify static shape/dtype legality when ShapeProp metadata is present."""
    lhs_meta = lhs.meta.get("tensor_meta")
    rhs_meta = rhs.meta.get("tensor_meta")
    if not isinstance(lhs_meta, TensorMetadata) or not isinstance(
        rhs_meta, TensorMetadata
    ):
        return True

    # Kernel assumes FP32 tensors with identical shapes (no broadcasting)
    if lhs_meta.dtype != torch.float32 or rhs_meta.dtype != torch.float32:
        return False
    if lhs_meta.shape != rhs_meta.shape:
        return False
    if len(lhs_meta.shape) == 0 or lhs_meta.shape[-1] != ln_module.normalized_shape[0]:
        return False
    if not ln_module.weight.is_cuda:
        return False

    return True

@overload
def fuse_add_layernorm(
    model: nn.Module,
    *,
    example_inputs: torch.Tensor | tuple[Any, ...] | None = None,
    return_stats: Literal[False] = False,
) -> fx.GraphModule: ...


@overload
def fuse_add_layernorm(
    model: nn.Module,
    *,
    example_inputs: torch.Tensor | tuple[Any, ...] | None = None,
    return_stats: Literal[True],
) -> tuple[fx.GraphModule, FusionStats]: ...

def fuse_add_layernorm(
    model: nn.Module,
    *,
    example_inputs: torch.Tensor | tuple[Any, ...] | None = None,
    return_stats: bool = False,
) -> fx.GraphModule | tuple[fx.GraphModule, FusionStats]:
    """Trace a model (if needed) and rewrite legal Add -> LayerNorm pairs.

    Args:
        model: An nn.Module or existing fx.GraphModule.
        example_inputs: Optional sample input(s) for ShapeProp static checks
            (verifies FP32 dtype, matching shapes / no broadcast, and CUDA).
        return_stats: If True, return (graph_module, FusionStats).

    Returns:
        A recompiled fx.GraphModule with fused_add_layernorm calls injected.
    """
    gm = model if isinstance(model, fx.GraphModule) else fx.symbolic_trace(model)

    if example_inputs is not None:
        inputs = (
            example_inputs
            if isinstance(example_inputs, tuple)
            else (example_inputs,)
        )
        with torch.no_grad():
            ShapeProp(gm).propagate(*inputs)

    graph = gm.graph
    modules = dict(gm.named_modules())
    stats = FusionStats()

    for node in list(graph.nodes):
        if node.op != "call_module":
            continue

        target_name = str(node.target)
        submod = modules.get(target_name)
        if not isinstance(submod, nn.LayerNorm):
            continue

        if len(node.args) != 1 or len(node.kwargs) != 0:
            continue

        add_node = node.args[0]
        if not isinstance(add_node, fx.Node) or not _is_add_node(add_node):
            continue

        stats.candidates += 1

        # 1. Single-consumer check: if anything else reads the unfused sum,
        # fusing would either break that consumer or duplicate the add.
        if len(add_node.users) != 1:
            stats.skipped_multi_use += 1
            continue

        # 2. Affine check: our CUDA kernel requires non-null weight and bias.
        if (
            not submod.elementwise_affine
            or submod.weight is None
            or submod.bias is None
        ):
            stats.skipped_non_affine += 1
            continue

        # 3. 1D normalized_shape check: kernel normalizes the last dim only.
        if len(submod.normalized_shape) != 1:
            stats.skipped_multi_dim_norm += 1
            continue

        # 4. Add semantics check: reject scalar adds, alpha != 1, out=.
        operands = _extract_add_operands(add_node)
        if operands is None:
            stats.skipped_unsupported_add += 1
            continue
        lhs, rhs = operands

        # 5. Optional ShapeProp metadata check (FP32, no broadcast, CUDA).
        if not _check_tensor_meta(lhs, rhs, submod):
            stats.skipped_shape_or_dtype += 1
            continue

        # Rewrite: insert get_attr for weight/bias + call_function(fused_op)
        with graph.inserting_before(node):
            weight_node = graph.get_attr(f"{target_name}.weight")
            bias_node = graph.get_attr(f"{target_name}.bias")
            fused_node = graph.call_function(
                fused_add_layernorm,
                args=(lhs, rhs, weight_node, bias_node, float(submod.eps)),
            )

        node.replace_all_uses_with(fused_node)
        graph.erase_node(node)
        graph.erase_node(add_node)
        stats.fused += 1

    graph.lint()
    gm.recompile()

    if return_stats:
        return gm, stats
    return gm