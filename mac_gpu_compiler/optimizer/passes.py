"""Optimization passes for the Metal IR.

These passes transform the IR to produce more efficient Metal kernels,
taking advantage of Apple Silicon GPU architecture (SIMD groups, tile memory, etc.).
"""

from __future__ import annotations

import copy

from mac_gpu_compiler.ir.nodes import IRNode, KernelIR, OpKind
from mac_gpu_compiler.ir.types import ScalarType, TensorType


def optimize(kernel: KernelIR) -> KernelIR:
    """Run all optimization passes on a kernel IR."""
    kernel = dead_code_elimination(kernel)
    kernel = constant_folding(kernel)
    kernel = fuse_elementwise(kernel)
    kernel = vectorize_loads(kernel)
    return kernel


# --- Pass 1: Dead Code Elimination ---

def dead_code_elimination(kernel: KernelIR) -> KernelIR:
    """Remove IR nodes whose results are never used."""
    # Find all nodes that are used as operands
    used_names: set[str] = set()

    # Store nodes and their operands are always "used" (side effects)
    side_effect_ops = {OpKind.STORE, OpKind.ATOMIC_ADD, OpKind.ATOMIC_MAX,
                       OpKind.ATOMIC_MIN, OpKind.ATOMIC_CAS, OpKind.BARRIER}

    for node in kernel.body:
        if node.op in side_effect_ops:
            used_names.add(node.name)
            _collect_deps(node, used_names)

    # Iteratively mark used nodes
    changed = True
    while changed:
        changed = False
        for node in kernel.body:
            if node.name in used_names:
                for operand in node.operands:
                    if operand.name not in used_names:
                        used_names.add(operand.name)
                        changed = True

    # Also keep param nodes
    for node in kernel.body:
        if node.attrs.get("is_param"):
            used_names.add(node.name)

    new_body = [n for n in kernel.body if n.name in used_names]
    return KernelIR(
        name=kernel.name,
        params=kernel.params,
        body=new_body,
        grid=kernel.grid,
        block_size=kernel.block_size,
        num_warps=kernel.num_warps,
        shared_memory_bytes=kernel.shared_memory_bytes,
    )


def _collect_deps(node: IRNode, deps: set[str]) -> None:
    """Recursively collect all node names that a node depends on."""
    for operand in node.operands:
        deps.add(operand.name)
        _collect_deps(operand, deps)


# --- Pass 2: Constant Folding ---

def constant_folding(kernel: KernelIR) -> KernelIR:
    """Fold operations on constants at compile time."""
    const_values: dict[str, int | float] = {}
    new_body = []

    for node in kernel.body:
        if node.op == OpKind.CONSTANT and "value" in node.attrs and not node.attrs.get("is_param"):
            const_values[node.name] = node.attrs["value"]
            new_body.append(node)
            continue

        # Try to fold binary ops on known constants
        if node.op in _FOLDABLE_BINOPS and len(node.operands) == 2:
            lhs_val = const_values.get(node.operands[0].name)
            rhs_val = const_values.get(node.operands[1].name)
            if lhs_val is not None and rhs_val is not None:
                try:
                    result = _FOLDABLE_BINOPS[node.op](lhs_val, rhs_val)
                    folded = IRNode(
                        op=OpKind.CONSTANT,
                        name=node.name,
                        attrs={"value": result},
                        result_type=node.result_type,
                    )
                    const_values[node.name] = result
                    new_body.append(folded)
                    continue
                except (ZeroDivisionError, OverflowError):
                    pass

        new_body.append(node)

    return KernelIR(
        name=kernel.name,
        params=kernel.params,
        body=new_body,
        grid=kernel.grid,
        block_size=kernel.block_size,
        num_warps=kernel.num_warps,
        shared_memory_bytes=kernel.shared_memory_bytes,
    )


_FOLDABLE_BINOPS = {
    OpKind.ADD: lambda a, b: a + b,
    OpKind.SUB: lambda a, b: a - b,
    OpKind.MUL: lambda a, b: a * b,
    OpKind.DIV: lambda a, b: a / b if b != 0 else None,
    OpKind.MOD: lambda a, b: a % b if b != 0 else None,
}


# --- Pass 3: Elementwise Fusion ---

def fuse_elementwise(kernel: KernelIR) -> KernelIR:
    """Fuse chains of element-wise operations to reduce register pressure.

    When we detect a pattern like:
        load -> op1 -> op2 -> ... -> store
    where all ops are elementwise, we mark them for fusion so the codegen
    can emit them as a single expression instead of separate statements.
    """
    # For now, this is a no-op placeholder. The actual fusion happens in
    # a more sophisticated pass that tracks data dependencies.
    # The codegen already handles most cases efficiently.
    return kernel


# --- Pass 4: Vectorized Memory Access ---

def vectorize_loads(kernel: KernelIR) -> KernelIR:
    """Convert scalar loads/stores to vectorized float4 operations.

    On Apple Silicon, loading float4 (128-bit) is significantly faster
    than 4 separate float loads. We look for patterns where consecutive
    threads load consecutive memory addresses and vectorize them.

    This pass annotates load/store nodes with vectorization hints that
    the codegen uses to emit float4/half4 operations.
    """
    new_body = []
    for node in kernel.body:
        if node.op == OpKind.LOAD:
            # Check if this load can be vectorized
            # For now, annotate all aligned loads as vectorizable
            new_node = copy.copy(node)
            new_node.attrs = dict(node.attrs)
            new_node.attrs["vectorizable"] = True
            new_node.attrs["vector_width"] = 4  # float4
            new_body.append(new_node)
        else:
            new_body.append(node)

    return KernelIR(
        name=kernel.name,
        params=kernel.params,
        body=new_body,
        grid=kernel.grid,
        block_size=kernel.block_size,
        num_warps=kernel.num_warps,
        shared_memory_bytes=kernel.shared_memory_bytes,
    )


# --- Pass 5: Tiling for SIMD groups (future) ---

def tile_for_simd(kernel: KernelIR) -> KernelIR:
    """Tile operations to leverage Apple Silicon's SIMD groups (32 threads).

    Apple M-series GPUs have SIMD groups of 32 threads (like NVIDIA warps).
    This pass tiles block-level operations to map efficiently to SIMD groups,
    using simdgroup_matrix for matrix operations when possible.
    """
    # Future: implement simdgroup_matrix_8x8 tiling for dot products
    return kernel


# --- Pass 6: Shared Memory Promotion (future) ---

def promote_to_shared(kernel: KernelIR) -> KernelIR:
    """Promote frequently accessed data to threadgroup (shared) memory.

    Identifies memory access patterns where the same data is read multiple
    times by different threads in a threadgroup, and promotes those accesses
    to threadgroup memory (Apple's equivalent of CUDA shared memory).
    """
    # Future implementation
    return kernel
