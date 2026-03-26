"""Tests for the IR builder and node system."""

from mac_gpu_compiler.ir.builder import IRBuilder
from mac_gpu_compiler.ir.nodes import OpKind
from mac_gpu_compiler.ir.types import PointerType, ScalarType, TensorType


def test_builder_program_id():
    b = IRBuilder()
    pid = b.program_id(0)
    assert pid.op == OpKind.PROGRAM_ID
    assert pid.attrs["axis"] == 0


def test_builder_arange():
    b = IRBuilder()
    idx = b.arange(0, 256)
    assert idx.op == OpKind.ARANGE
    assert idx.attrs["start"] == 0
    assert idx.attrs["end"] == 256
    assert isinstance(idx.result_type, TensorType)
    assert idx.result_type.shape == (256,)


def test_builder_arithmetic():
    b = IRBuilder()
    a = b.constant(3)
    c = b.constant(5)
    result = b.add(a, c)
    assert result.op == OpKind.ADD
    assert len(result.operands) == 2


def test_builder_load_store():
    b = IRBuilder()
    param = b.add_param("x_ptr", PointerType(ScalarType.FLOAT32))
    offsets = b.arange(0, 256)
    ptr_node = b.constant(0)  # placeholder
    loaded = b.load(ptr_node, offsets)
    assert loaded.op == OpKind.LOAD
    assert loaded.result_type.element_type == ScalarType.FLOAT32


def test_builder_comparison():
    b = IRBuilder()
    a = b.constant(3)
    c = b.constant(5)
    cmp = b.lt(a, c)
    assert cmp.op == OpKind.LT


def test_builder_math_functions():
    b = IRBuilder()
    x = b.constant(1.0, ScalarType.FLOAT32)
    e = b.exp(x)
    assert e.op == OpKind.EXP
    l = b.log(x)
    assert l.op == OpKind.LOG
    s = b.sqrt(x)
    assert s.op == OpKind.SQRT
    t = b.tanh(x)
    assert t.op == OpKind.TANH


def test_builder_reduce():
    b = IRBuilder()
    x = b.arange(0, 256)
    s = b.reduce_sum(x)
    assert s.op == OpKind.REDUCE_SUM
    m = b.reduce_max(x)
    assert m.op == OpKind.REDUCE_MAX


def test_build_kernel():
    b = IRBuilder()
    b.add_param("x_ptr", PointerType(ScalarType.FLOAT32))
    b.add_param("out_ptr", PointerType(ScalarType.FLOAT32))
    pid = b.program_id(0)
    idx = b.arange(0, 256)
    kernel = b.build_kernel("test_kernel", block_size=256)
    assert kernel.name == "test_kernel"
    assert len(kernel.params) == 2
    assert kernel.block_size == 256


def test_types():
    ft = ScalarType.FLOAT32
    assert ft.metal_name == "float"
    assert ft.byte_size == 4

    ht = ScalarType.FLOAT16
    assert ht.metal_name == "half"
    assert ht.byte_size == 2

    pt = PointerType(ScalarType.FLOAT32)
    assert pt.metal_name == "device float*"

    tt = TensorType(ScalarType.FLOAT32, (256,))
    assert tt.numel == 256
