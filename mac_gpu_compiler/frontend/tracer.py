"""Kernel tracer — executes a Python kernel function to build IR.

Instead of executing the kernel eagerly, the tracer intercepts all operations
and builds an IR graph. This is similar to how torch.fx traces PyTorch models.
"""

from __future__ import annotations

from typing import Any

from mac_gpu_compiler.ir.builder import IRBuilder
from mac_gpu_compiler.ir.nodes import IRNode, KernelIR, OpKind
from mac_gpu_compiler.ir.types import ConstExprType, PointerType, ScalarType, TensorType
from mac_gpu_compiler.frontend.language import TracedValue, constexpr

# Global active tracer (thread-local in production, simple global for now)
_active_tracer: KernelTracer | None = None

# Map from string dtype to ScalarType
_DTYPE_MAP = {
    "float32": ScalarType.FLOAT32,
    "float16": ScalarType.FLOAT16,
    "bfloat16": ScalarType.BFLOAT16,
    "int32": ScalarType.INT32,
    "int16": ScalarType.INT16,
    "int8": ScalarType.INT8,
    "uint32": ScalarType.UINT32,
    None: ScalarType.FLOAT32,
}


class KernelTracer:
    """Traces a kernel function to produce IR."""

    def __init__(self, block_size: int = 256):
        self.builder = IRBuilder()
        self.block_size = block_size
        self._param_nodes: dict[str, IRNode] = {}

    def trace(self, fn, param_names: list[str], constexpr_values: dict[str, Any]) -> KernelIR:
        """Trace a kernel function and return its IR."""
        global _active_tracer
        old_tracer = _active_tracer
        _active_tracer = self

        try:
            # Create traced values for each parameter
            args = []
            for name in param_names:
                if name in constexpr_values:
                    val = constexpr_values[name]
                    tv = TracedValue(name=name)
                    tv._ir_node = self.builder.constant(val)
                    tv._ir_node.attrs["constexpr_name"] = name
                    tv._tracer = self
                    args.append(val)  # pass actual value for constexprs
                else:
                    # Pointer parameter
                    node = IRNode(
                        op=OpKind.CONSTANT,
                        name=f"%param_{name}",
                        attrs={"param_name": name, "is_param": True},
                        result_type=PointerType(ScalarType.FLOAT32),
                    )
                    self.builder._nodes.append(node)
                    self._param_nodes[name] = node
                    tv = TracedValue(ir_node=node, name=name)
                    tv._tracer = self
                    self.builder.add_param(name, PointerType(ScalarType.FLOAT32))
                    args.append(tv)

            # Execute the kernel function — this builds the IR via traced operations
            fn(*args)

            return self.builder.build_kernel(
                name=fn.__name__,
                block_size=self.block_size,
            )
        finally:
            _active_tracer = old_tracer

    def _to_ir_node(self, val) -> IRNode:
        """Convert a value to an IR node."""
        if isinstance(val, TracedValue):
            return val._ir_node
        if isinstance(val, (int, float)):
            return self.builder.constant(val)
        raise TypeError(f"Cannot convert {type(val)} to IR node")

    def _wrap(self, node: IRNode) -> TracedValue:
        """Wrap an IR node in a TracedValue."""
        tv = TracedValue(ir_node=node, name=node.name)
        tv._tracer = self
        return tv

    # --- Tracing operations ---

    def trace_binop(self, op: str, lhs, rhs) -> TracedValue:
        lhs_node = self._to_ir_node(lhs)
        rhs_node = self._to_ir_node(rhs)
        method = getattr(self.builder, op, None)
        if method is None:
            raise ValueError(f"Unknown binary op: {op}")
        return self._wrap(method(lhs_node, rhs_node))

    def trace_unaryop(self, op: str, x) -> TracedValue:
        x_node = self._to_ir_node(x)
        if op == "neg":
            zero = self.builder.constant(0)
            return self._wrap(self.builder.sub(zero, x_node))
        raise ValueError(f"Unknown unary op: {op}")

    def trace_program_id(self, axis: int) -> TracedValue:
        return self._wrap(self.builder.program_id(axis))

    def trace_arange(self, start: int, end: int) -> TracedValue:
        return self._wrap(self.builder.arange(start, end))

    def trace_load(self, ptr: TracedValue, mask: TracedValue | None, other: float) -> TracedValue:
        ptr_node = self._to_ir_node(ptr)
        # For load, ptr is actually ptr + offsets, so we split if it's an ADD
        if ptr_node.op == OpKind.ADD:
            base_ptr = ptr_node.operands[0]
            offsets = ptr_node.operands[1]
        else:
            base_ptr = ptr_node
            offsets = self.builder.arange(0, self.block_size)

        mask_node = self._to_ir_node(mask) if mask is not None else None
        return self._wrap(self.builder.load(base_ptr, offsets, mask_node))

    def trace_store(self, ptr: TracedValue, value: TracedValue, mask: TracedValue | None) -> None:
        ptr_node = self._to_ir_node(ptr)
        value_node = self._to_ir_node(value)

        if ptr_node.op == OpKind.ADD:
            base_ptr = ptr_node.operands[0]
            offsets = ptr_node.operands[1]
        else:
            base_ptr = ptr_node
            offsets = self.builder.arange(0, self.block_size)

        mask_node = self._to_ir_node(mask) if mask is not None else None
        self.builder.store(base_ptr, offsets, value_node, mask_node)

    def trace_dot(self, a: TracedValue, b: TracedValue) -> TracedValue:
        return self._wrap(self.builder.dot(self._to_ir_node(a), self._to_ir_node(b)))

    def trace_where(self, cond: TracedValue, true_val: TracedValue, false_val: TracedValue) -> TracedValue:
        return self._wrap(self.builder.where(
            self._to_ir_node(cond),
            self._to_ir_node(true_val),
            self._to_ir_node(false_val),
        ))

    def trace_zeros(self, shape, dtype) -> TracedValue:
        return self._wrap(self.builder.zeros(shape, _DTYPE_MAP.get(dtype, ScalarType.FLOAT32)))

    def trace_full(self, shape, value, dtype) -> TracedValue:
        return self._wrap(self.builder.full(shape, value, _DTYPE_MAP.get(dtype, ScalarType.FLOAT32)))

    def trace_math(self, func: str, x: TracedValue) -> TracedValue:
        method = getattr(self.builder, func)
        return self._wrap(method(self._to_ir_node(x)))

    def trace_reduce(self, kind: str, x: TracedValue, axis: int) -> TracedValue:
        method = getattr(self.builder, f"reduce_{kind}")
        return self._wrap(method(self._to_ir_node(x), axis))

    def trace_cast(self, x: TracedValue, dtype) -> TracedValue:
        return self._wrap(self.builder.cast(self._to_ir_node(x), _DTYPE_MAP.get(dtype, ScalarType.FLOAT32)))

    def trace_atomic(self, kind: str, ptr: TracedValue, value: TracedValue) -> TracedValue:
        method = getattr(self.builder, f"atomic_{kind}")
        return self._wrap(method(self._to_ir_node(ptr), self._to_ir_node(ptr), self._to_ir_node(value)))
