"""Metal Triton-like language primitives (the `mt` module).

Users write kernels using these primitives:
    pid = mt.program_id(0)
    offsets = pid * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    x = mt.load(ptr + offsets, mask=mask)
    mt.store(out_ptr + offsets, x + y, mask=mask)

During tracing, these build up an IR graph instead of executing eagerly.
"""

from __future__ import annotations

from typing import Any


class _ConstExprMeta(type):
    """Metaclass so `mt.constexpr` can be used as a type annotation."""
    pass


class constexpr(metaclass=_ConstExprMeta):
    """Marks a kernel parameter as a compile-time constant."""

    def __init__(self, value: Any = None):
        self.value = value


class TracedValue:
    """A value being traced during kernel compilation.

    Supports arithmetic operators so that expressions like `pid * BLOCK_SIZE`
    build IR nodes instead of computing eagerly.
    """

    def __init__(self, ir_node=None, name: str = ""):
        self._ir_node = ir_node
        self._name = name
        self._tracer = None  # set by the active tracer

    def _get_tracer(self):
        if self._tracer is not None:
            return self._tracer
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        return _active_tracer

    # --- Arithmetic ---

    def __add__(self, other):
        tracer = self._get_tracer()
        if tracer is None:
            return NotImplemented
        return tracer.trace_binop("add", self, other)

    def __radd__(self, other):
        tracer = self._get_tracer()
        if tracer is None:
            return NotImplemented
        return tracer.trace_binop("add", other, self)

    def __sub__(self, other):
        tracer = self._get_tracer()
        if tracer is None:
            return NotImplemented
        return tracer.trace_binop("sub", self, other)

    def __rsub__(self, other):
        tracer = self._get_tracer()
        if tracer is None:
            return NotImplemented
        return tracer.trace_binop("sub", other, self)

    def __mul__(self, other):
        tracer = self._get_tracer()
        if tracer is None:
            return NotImplemented
        return tracer.trace_binop("mul", self, other)

    def __rmul__(self, other):
        tracer = self._get_tracer()
        if tracer is None:
            return NotImplemented
        return tracer.trace_binop("mul", other, self)

    def __truediv__(self, other):
        tracer = self._get_tracer()
        if tracer is None:
            return NotImplemented
        return tracer.trace_binop("div", self, other)

    def __mod__(self, other):
        tracer = self._get_tracer()
        if tracer is None:
            return NotImplemented
        return tracer.trace_binop("mod", self, other)

    def __neg__(self):
        tracer = self._get_tracer()
        if tracer is None:
            return NotImplemented
        return tracer.trace_unaryop("neg", self)

    # --- Comparison ---

    def __lt__(self, other):
        tracer = self._get_tracer()
        if tracer is None:
            return NotImplemented
        return tracer.trace_binop("lt", self, other)

    def __le__(self, other):
        tracer = self._get_tracer()
        if tracer is None:
            return NotImplemented
        return tracer.trace_binop("le", self, other)

    def __gt__(self, other):
        tracer = self._get_tracer()
        if tracer is None:
            return NotImplemented
        return tracer.trace_binop("gt", self, other)

    def __ge__(self, other):
        tracer = self._get_tracer()
        if tracer is None:
            return NotImplemented
        return tracer.trace_binop("ge", self, other)

    def __eq__(self, other):
        tracer = self._get_tracer()
        if tracer is None:
            return NotImplemented
        return tracer.trace_binop("eq", self, other)

    def __ne__(self, other):
        tracer = self._get_tracer()
        if tracer is None:
            return NotImplemented
        return tracer.trace_binop("ne", self, other)

    def __repr__(self) -> str:
        return f"TracedValue({self._name})"

    def to(self, dtype):
        """Cast to a different dtype."""
        tracer = self._get_tracer()
        if tracer is None:
            return self
        return tracer.trace_cast(self, dtype)


class _MetalLang:
    """The `mt` module — provides Triton-like GPU programming primitives."""

    constexpr = constexpr

    # Dtype aliases
    float32 = "float32"
    float16 = "float16"
    bfloat16 = "bfloat16"
    int32 = "int32"
    int16 = "int16"
    int8 = "int8"
    uint32 = "uint32"

    def program_id(self, axis: int = 0) -> TracedValue:
        """Get the program (threadgroup) ID along the given axis."""
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        if _active_tracer is None:
            raise RuntimeError("mt.program_id() can only be called inside a @metal_kernel")
        return _active_tracer.trace_program_id(axis)

    def arange(self, start: int, end: int) -> TracedValue:
        """Create a range [start, end) distributed across threads."""
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        if _active_tracer is None:
            raise RuntimeError("mt.arange() can only be called inside a @metal_kernel")
        return _active_tracer.trace_arange(start, end)

    def load(self, ptr: TracedValue, mask: TracedValue | None = None, other: float = 0.0) -> TracedValue:
        """Load data from a pointer with optional mask."""
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        if _active_tracer is None:
            raise RuntimeError("mt.load() can only be called inside a @metal_kernel")
        return _active_tracer.trace_load(ptr, mask, other)

    def store(self, ptr: TracedValue, value: TracedValue, mask: TracedValue | None = None) -> None:
        """Store data to a pointer with optional mask."""
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        if _active_tracer is None:
            raise RuntimeError("mt.store() can only be called inside a @metal_kernel")
        _active_tracer.trace_store(ptr, value, mask)

    def dot(self, a: TracedValue, b: TracedValue) -> TracedValue:
        """Matrix multiplication of two 2D blocks."""
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        if _active_tracer is None:
            raise RuntimeError("mt.dot() can only be called inside a @metal_kernel")
        return _active_tracer.trace_dot(a, b)

    def where(self, cond: TracedValue, true_val: TracedValue, false_val: TracedValue) -> TracedValue:
        """Element-wise conditional selection."""
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        if _active_tracer is None:
            raise RuntimeError("mt.where() can only be called inside a @metal_kernel")
        return _active_tracer.trace_where(cond, true_val, false_val)

    def zeros(self, shape: tuple[int, ...], dtype=None) -> TracedValue:
        """Create a zero-filled block."""
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        if _active_tracer is None:
            raise RuntimeError("mt.zeros() can only be called inside a @metal_kernel")
        return _active_tracer.trace_zeros(shape, dtype)

    def full(self, shape: tuple[int, ...], value: float, dtype=None) -> TracedValue:
        """Create a block filled with a constant value."""
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        if _active_tracer is None:
            raise RuntimeError("mt.full() can only be called inside a @metal_kernel")
        return _active_tracer.trace_full(shape, value, dtype)

    # --- Math functions ---

    def exp(self, x: TracedValue) -> TracedValue:
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        return _active_tracer.trace_math("exp", x)

    def log(self, x: TracedValue) -> TracedValue:
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        return _active_tracer.trace_math("log", x)

    def sqrt(self, x: TracedValue) -> TracedValue:
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        return _active_tracer.trace_math("sqrt", x)

    def rsqrt(self, x: TracedValue) -> TracedValue:
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        return _active_tracer.trace_math("rsqrt", x)

    def abs(self, x: TracedValue) -> TracedValue:
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        return _active_tracer.trace_math("abs", x)

    def tanh(self, x: TracedValue) -> TracedValue:
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        return _active_tracer.trace_math("tanh", x)

    def sin(self, x: TracedValue) -> TracedValue:
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        return _active_tracer.trace_math("sin", x)

    def cos(self, x: TracedValue) -> TracedValue:
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        return _active_tracer.trace_math("cos", x)

    # --- Reduction ---

    def sum(self, x: TracedValue, axis: int = 0) -> TracedValue:
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        return _active_tracer.trace_reduce("sum", x, axis)

    def max(self, x: TracedValue, axis: int = 0) -> TracedValue:
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        return _active_tracer.trace_reduce("max", x, axis)

    def min(self, x: TracedValue, axis: int = 0) -> TracedValue:
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        return _active_tracer.trace_reduce("min", x, axis)

    # --- Atomic ---

    def atomic_add(self, ptr: TracedValue, value: TracedValue) -> TracedValue:
        from mac_gpu_compiler.frontend.tracer import _active_tracer
        return _active_tracer.trace_atomic("add", ptr, value)


# Singleton instance
mt = _MetalLang()
