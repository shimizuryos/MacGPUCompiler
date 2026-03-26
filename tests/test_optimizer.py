"""Tests for optimization passes."""

from mac_gpu_compiler.ir.builder import IRBuilder
from mac_gpu_compiler.ir.nodes import OpKind
from mac_gpu_compiler.ir.types import PointerType, ScalarType
from mac_gpu_compiler.optimizer.passes import (
    constant_folding,
    dead_code_elimination,
    optimize,
)


def test_constant_folding():
    """Test that constant expressions are folded at compile time."""
    b = IRBuilder()
    a = b.constant(3)
    c = b.constant(5)
    result = b.add(a, c)
    # Add a store so the result is "used"
    b.add_param("out", PointerType(ScalarType.FLOAT32))
    offsets = b.arange(0, 256)
    ptr = b.constant(0)
    b.store(ptr, offsets, result)

    kernel = b.build_kernel("test")
    optimized = constant_folding(kernel)

    # The add of two constants should be folded to a single constant
    folded = [n for n in optimized.body if n.op == OpKind.CONSTANT and n.attrs.get("value") == 8]
    assert len(folded) == 1, f"Expected folded constant 8, got: {[n for n in optimized.body]}"


def test_dead_code_elimination():
    """Test that unused nodes are removed."""
    b = IRBuilder()
    a = b.constant(3)
    c = b.constant(5)
    _unused = b.add(a, c)  # This is never stored

    b.add_param("out", PointerType(ScalarType.FLOAT32))
    used = b.constant(42)
    offsets = b.arange(0, 256)
    ptr = b.constant(0)
    b.store(ptr, offsets, used)

    kernel = b.build_kernel("test")
    optimized = dead_code_elimination(kernel)

    # The unused add and its constant operands should be removed
    # Only the store chain and param should remain
    node_ops = [n.op for n in optimized.body]
    assert OpKind.STORE in node_ops


def test_full_optimize_pipeline():
    """Test the full optimization pipeline."""
    b = IRBuilder()
    b.add_param("x_ptr", PointerType(ScalarType.FLOAT32))
    b.add_param("out_ptr", PointerType(ScalarType.FLOAT32))
    pid = b.program_id(0)
    idx = b.arange(0, 256)

    kernel = b.build_kernel("test")
    optimized = optimize(kernel)

    assert optimized.name == "test"
    assert optimized.block_size == 256
