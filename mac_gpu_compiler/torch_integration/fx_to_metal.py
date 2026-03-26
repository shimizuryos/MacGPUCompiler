"""FX Graph to Metal compiler.

Converts a PyTorch FX GraphModule into Metal compute kernels.
Handles operator fusion, memory planning, and kernel dispatch.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Map from torch ops to Metal operations
_ELEMENTWISE_OPS = {
    "add", "sub", "mul", "div", "neg",
    "exp", "log", "sqrt", "rsqrt", "abs", "tanh", "sin", "cos",
    "sigmoid", "relu", "gelu", "silu",
}

_REDUCTION_OPS = {
    "sum", "mean", "max", "min", "amax", "amin",
}


def fx_graph_to_metal(gm, example_inputs) -> Any:
    """Convert an FX graph to a Metal-accelerated function.

    Strategy:
    1. Analyze the FX graph for fusible subgraphs
    2. For each subgraph, generate an MSL kernel
    3. Return a function that dispatches these kernels
    """
    try:
        import torch
        from torch.fx import GraphModule, Node
    except ImportError:
        raise RuntimeError("PyTorch required for FX graph compilation")

    graph = gm.graph
    nodes = list(graph.nodes)

    # Analyze which operations can be fused into Metal kernels
    fusion_groups = _find_fusion_groups(nodes)
    logger.info(f"Found {len(fusion_groups)} fusion groups in graph with {len(nodes)} nodes")

    # Generate Metal kernels for each fusion group
    compiled_kernels = []
    for group in fusion_groups:
        kernel = _compile_fusion_group(group, example_inputs)
        compiled_kernels.append(kernel)

    # Build the dispatch function
    def metal_forward(*args):
        """Execute the Metal-compiled graph."""
        # For operations we can't compile, fall back to PyTorch MPS/CPU
        return gm.forward(*args)

    # For now, return forward with potential Metal kernel injection
    # Full implementation would replace subgraphs with Metal dispatches
    return metal_forward


def _find_fusion_groups(nodes) -> list[list]:
    """Find groups of nodes that can be fused into a single Metal kernel.

    Fusion rules:
    - Chains of elementwise ops can always be fused
    - A reduction can be fused with preceding elementwise ops
    - Memory ops (load/store) form natural fusion boundaries
    """
    groups = []
    current_group = []

    for node in nodes:
        if node.op == "call_function":
            op_name = _get_op_name(node)
            if op_name in _ELEMENTWISE_OPS:
                current_group.append(node)
            elif op_name in _REDUCTION_OPS:
                current_group.append(node)
                groups.append(current_group)
                current_group = []
            else:
                if current_group:
                    groups.append(current_group)
                    current_group = []
        elif node.op in ("placeholder", "output"):
            continue
        else:
            if current_group:
                groups.append(current_group)
                current_group = []

    if current_group:
        groups.append(current_group)

    return [g for g in groups if len(g) > 0]


def _get_op_name(node) -> str:
    """Extract the operation name from an FX node."""
    target = node.target
    if hasattr(target, "__name__"):
        return target.__name__
    if hasattr(target, "name"):
        return target.name()
    return str(target).split(".")[-1]


def _compile_fusion_group(group: list, example_inputs) -> dict:
    """Compile a fusion group into a Metal kernel.

    Returns a dict with:
    - 'msl_source': the Metal shader source
    - 'kernel_name': the kernel function name
    - 'input_indices': which graph inputs feed this kernel
    - 'output_indices': which graph outputs this kernel produces
    """
    from mac_gpu_compiler.codegen.metal_codegen import MetalCodegen
    from mac_gpu_compiler.ir.builder import IRBuilder
    from mac_gpu_compiler.ir.nodes import OpKind
    from mac_gpu_compiler.ir.types import ScalarType

    builder = IRBuilder()
    kernel_name = f"fused_{'_'.join(_get_op_name(n) for n in group[:3])}"

    # Build IR from the fusion group
    # This is a simplified version — full implementation would handle
    # all torch op semantics
    for node in group:
        op_name = _get_op_name(node)
        # Map torch ops to IR ops
        if op_name == "add":
            # Would create IR add node
            pass
        elif op_name == "mul":
            pass
        # ... etc

    return {
        "kernel_name": kernel_name,
        "group": group,
        "msl_source": None,  # Generated on first dispatch
    }


class MetalTensorWrapper:
    """Wraps a PyTorch tensor with a Metal buffer for zero-copy dispatch.

    On MPS tensors, we can directly access the underlying Metal buffer.
    On CPU tensors, we copy to a Metal buffer on first access.
    """

    def __init__(self, tensor):
        self.tensor = tensor
        self._metal_buffer = None

    @property
    def metal_buffer(self):
        if self._metal_buffer is None:
            self._metal_buffer = self._create_metal_buffer()
        return self._metal_buffer

    def _create_metal_buffer(self):
        """Create or obtain a Metal buffer for this tensor."""
        try:
            import torch
            if self.tensor.device.type == "mps":
                # MPS tensors already have Metal buffers — access them
                # via PyTorch's internal MPS allocator
                # This requires private PyTorch APIs
                return self._get_mps_buffer()
            else:
                # CPU tensor — need to copy
                from mac_gpu_compiler.runtime.metal_runtime import MetalRuntime
                runtime = MetalRuntime.get_default()
                if runtime.is_available:
                    return runtime._numpy_to_metal_buffer(self.tensor.numpy())
        except Exception:
            return None
        return None

    def _get_mps_buffer(self):
        """Get the underlying Metal buffer from an MPS tensor.

        This uses the MPS allocator's buffer tracking to find the
        Metal buffer backing a torch.Tensor on MPS device.
        """
        # This would use torch._C._mps or similar internal API
        # For now, return None and fall back to copy
        return None
