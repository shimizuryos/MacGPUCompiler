"""IR node definitions — the core intermediate representation.

Each node represents a single operation in the compute graph.
The IR is designed to be close to Metal's execution model while remaining
high-level enough for optimization passes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from mac_gpu_compiler.ir.types import ConstExprType, PointerType, ScalarType, TensorType


class OpKind(Enum):
    """Categories of IR operations."""

    # Memory
    LOAD = auto()
    STORE = auto()

    # Arithmetic
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    MOD = auto()
    NEG = auto()

    # Comparison
    EQ = auto()
    NE = auto()
    LT = auto()
    LE = auto()
    GT = auto()
    GE = auto()

    # Bitwise
    AND = auto()
    OR = auto()
    XOR = auto()
    SHL = auto()
    SHR = auto()

    # Math functions
    EXP = auto()
    LOG = auto()
    SQRT = auto()
    RSQRT = auto()
    ABS = auto()
    TANH = auto()
    SIN = auto()
    COS = auto()
    FLOOR = auto()
    CEIL = auto()

    # Reduction
    REDUCE_SUM = auto()
    REDUCE_MAX = auto()
    REDUCE_MIN = auto()

    # Matrix
    DOT = auto()

    # Control
    PROGRAM_ID = auto()
    ARANGE = auto()
    ZEROS = auto()
    FULL = auto()
    WHERE = auto()
    CAST = auto()

    # Atomic
    ATOMIC_ADD = auto()
    ATOMIC_MAX = auto()
    ATOMIC_MIN = auto()
    ATOMIC_CAS = auto()

    # Constants
    CONSTANT = auto()

    # Special
    BARRIER = auto()  # threadgroup_barrier


@dataclass
class IRNode:
    """A single operation in the IR graph."""

    op: OpKind
    name: str  # SSA name (e.g., "%0", "%load_1")
    operands: list[IRNode] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    result_type: ScalarType | TensorType | PointerType | ConstExprType | None = None

    def __repr__(self) -> str:
        ops = ", ".join(o.name for o in self.operands)
        attrs_str = ""
        if self.attrs:
            attrs_str = " {" + ", ".join(f"{k}={v}" for k, v in self.attrs.items()) + "}"
        return f"{self.name} = {self.op.name}({ops}){attrs_str}"


@dataclass
class KernelIR:
    """Complete IR for a single kernel function.

    Contains the parameter list, body (list of IR nodes in execution order),
    and grid/block configuration.
    """

    name: str
    params: list[KernelParam]
    body: list[IRNode]
    grid: tuple[IRNode | int, ...] = ()  # launch grid dimensions
    block_size: int = 256  # threads per threadgroup
    num_warps: int = 4
    shared_memory_bytes: int = 0

    def __repr__(self) -> str:
        params_str = ", ".join(str(p) for p in self.params)
        body_str = "\n  ".join(str(n) for n in self.body)
        return f"kernel {self.name}({params_str}) {{\n  {body_str}\n}}"


@dataclass
class KernelParam:
    """A kernel function parameter."""

    name: str
    param_type: ScalarType | PointerType | ConstExprType
    is_constexpr: bool = False

    def __repr__(self) -> str:
        return f"{self.name}: {self.param_type}"
