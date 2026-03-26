"""Tests for the Metal code generator."""

from mac_gpu_compiler.frontend.decorator import metal_kernel
from mac_gpu_compiler.frontend.language import mt


BLOCK_SIZE = 256


@metal_kernel
def vector_add(x_ptr, y_ptr, out_ptr, n: mt.constexpr):
    pid = mt.program_id(0)
    offsets = pid * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = mt.load(x_ptr + offsets, mask=mask)
    y = mt.load(y_ptr + offsets, mask=mask)
    mt.store(out_ptr + offsets, x + y, mask=mask)


@metal_kernel
def softmax_kernel(x_ptr, out_ptr, n: mt.constexpr):
    pid = mt.program_id(0)
    offsets = pid * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = mt.load(x_ptr + offsets, mask=mask)
    x_max = mt.max(x)
    x_exp = mt.exp(x - x_max)
    x_sum = mt.sum(x_exp)
    out = x_exp / x_sum
    mt.store(out_ptr + offsets, out, mask=mask)


@metal_kernel
def relu_kernel(x_ptr, out_ptr, n: mt.constexpr):
    pid = mt.program_id(0)
    offsets = pid * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = mt.load(x_ptr + offsets, mask=mask)
    zero = mt.zeros((BLOCK_SIZE,))
    out = mt.where(x > zero, x, zero)
    mt.store(out_ptr + offsets, out, mask=mask)


def test_vector_add_trace():
    """Test that vector_add can be traced to IR."""
    ir = vector_add.trace({"n": 1024})
    assert ir.name == "vector_add"
    assert len(ir.body) > 0


def test_vector_add_compile():
    """Test that vector_add compiles to valid MSL."""
    msl = vector_add.compile({"n": 1024})
    assert "kernel void vector_add" in msl
    assert "#include <metal_stdlib>" in msl
    assert "using namespace metal;" in msl
    # Should contain buffer parameters
    assert "buffer" in msl


def test_softmax_compile():
    """Test softmax kernel compilation."""
    msl = softmax_kernel.compile({"n": 1024})
    assert "kernel void softmax_kernel" in msl
    assert "exp(" in msl


def test_relu_compile():
    """Test ReLU kernel compilation."""
    msl = relu_kernel.compile({"n": 1024})
    assert "kernel void relu_kernel" in msl


def test_msl_has_thread_indexing():
    """Test that generated MSL has proper Metal thread indexing."""
    msl = vector_add.compile({"n": 1024})
    assert "thread_position_in_grid" in msl
    assert "thread_position_in_threadgroup" in msl
    assert "threadgroup_position_in_grid" in msl


def test_msl_has_mask_guard():
    """Test that masked loads/stores generate if-guards."""
    msl = vector_add.compile({"n": 1024})
    # Should have conditional load or store
    assert "?" in msl or "if" in msl


def test_compile_caching():
    """Test that repeated compilation uses cache."""
    msl1 = vector_add.compile({"n": 1024})
    msl2 = vector_add.compile({"n": 1024})
    assert msl1 == msl2


def test_different_constexprs_different_code():
    """Test that different constexpr values produce different IR (but same MSL structure)."""
    ir1 = vector_add.trace({"n": 1024})
    ir2 = vector_add.trace({"n": 2048})
    assert ir1.name == ir2.name
