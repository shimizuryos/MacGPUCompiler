"""IR Builder — constructs IR nodes with SSA naming."""

from __future__ import annotations

from mac_gpu_compiler.ir.nodes import IRNode, KernelIR, KernelParam, OpKind
from mac_gpu_compiler.ir.types import ConstExprType, PointerType, ScalarType, TensorType


class IRBuilder:
    """Builds IR nodes with automatic SSA name generation."""

    def __init__(self) -> None:
        self._counter = 0
        self._nodes: list[IRNode] = []
        self._params: list[KernelParam] = []

    def _next_name(self, hint: str = "") -> str:
        name = f"%{hint}_{self._counter}" if hint else f"%{self._counter}"
        self._counter += 1
        return name

    def _emit(self, node: IRNode) -> IRNode:
        self._nodes.append(node)
        return node

    # --- Memory ops ---

    def load(
        self, ptr: IRNode, offsets: IRNode, mask: IRNode | None = None, dtype: ScalarType = ScalarType.FLOAT32
    ) -> IRNode:
        operands = [ptr, offsets]
        if mask is not None:
            operands.append(mask)
        return self._emit(IRNode(
            op=OpKind.LOAD,
            name=self._next_name("load"),
            operands=operands,
            attrs={"has_mask": mask is not None},
            result_type=TensorType(dtype, offsets.attrs.get("shape", (256,))),
        ))

    def store(self, ptr: IRNode, offsets: IRNode, value: IRNode, mask: IRNode | None = None) -> IRNode:
        operands = [ptr, offsets, value]
        if mask is not None:
            operands.append(mask)
        return self._emit(IRNode(
            op=OpKind.STORE,
            name=self._next_name("store"),
            operands=operands,
            attrs={"has_mask": mask is not None},
        ))

    # --- Arithmetic ---

    def add(self, lhs: IRNode, rhs: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.ADD, name=self._next_name("add"),
            operands=[lhs, rhs], result_type=lhs.result_type,
        ))

    def sub(self, lhs: IRNode, rhs: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.SUB, name=self._next_name("sub"),
            operands=[lhs, rhs], result_type=lhs.result_type,
        ))

    def mul(self, lhs: IRNode, rhs: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.MUL, name=self._next_name("mul"),
            operands=[lhs, rhs], result_type=lhs.result_type,
        ))

    def div(self, lhs: IRNode, rhs: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.DIV, name=self._next_name("div"),
            operands=[lhs, rhs], result_type=lhs.result_type,
        ))

    # --- Comparison ---

    def lt(self, lhs: IRNode, rhs: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.LT, name=self._next_name("lt"),
            operands=[lhs, rhs], result_type=TensorType(ScalarType.BOOL, (256,)),
        ))

    def le(self, lhs: IRNode, rhs: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.LE, name=self._next_name("le"),
            operands=[lhs, rhs], result_type=TensorType(ScalarType.BOOL, (256,)),
        ))

    def gt(self, lhs: IRNode, rhs: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.GT, name=self._next_name("gt"),
            operands=[lhs, rhs], result_type=TensorType(ScalarType.BOOL, (256,)),
        ))

    def eq(self, lhs: IRNode, rhs: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.EQ, name=self._next_name("eq"),
            operands=[lhs, rhs], result_type=TensorType(ScalarType.BOOL, (256,)),
        ))

    # --- Math ---

    def exp(self, x: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.EXP, name=self._next_name("exp"),
            operands=[x], result_type=x.result_type,
        ))

    def log(self, x: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.LOG, name=self._next_name("log"),
            operands=[x], result_type=x.result_type,
        ))

    def sqrt(self, x: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.SQRT, name=self._next_name("sqrt"),
            operands=[x], result_type=x.result_type,
        ))

    def tanh(self, x: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.TANH, name=self._next_name("tanh"),
            operands=[x], result_type=x.result_type,
        ))

    def abs(self, x: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.ABS, name=self._next_name("abs"),
            operands=[x], result_type=x.result_type,
        ))

    # --- Reduction ---

    def reduce_sum(self, x: IRNode, axis: int = 0) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.REDUCE_SUM, name=self._next_name("reduce_sum"),
            operands=[x], attrs={"axis": axis},
            result_type=ScalarType.FLOAT32,
        ))

    def reduce_max(self, x: IRNode, axis: int = 0) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.REDUCE_MAX, name=self._next_name("reduce_max"),
            operands=[x], attrs={"axis": axis},
            result_type=ScalarType.FLOAT32,
        ))

    # --- Matrix ---

    def dot(self, a: IRNode, b: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.DOT, name=self._next_name("dot"),
            operands=[a, b],
            result_type=TensorType(ScalarType.FLOAT32, (256,)),  # shape resolved later
        ))

    # --- Control ---

    def program_id(self, axis: int = 0) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.PROGRAM_ID, name=self._next_name("pid"),
            attrs={"axis": axis},
            result_type=ScalarType.UINT32,
        ))

    def arange(self, start: int, end: int) -> IRNode:
        size = end - start
        return self._emit(IRNode(
            op=OpKind.ARANGE, name=self._next_name("arange"),
            attrs={"start": start, "end": end, "shape": (size,)},
            result_type=TensorType(ScalarType.INT32, (size,)),
        ))

    def zeros(self, shape: tuple[int, ...], dtype: ScalarType = ScalarType.FLOAT32) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.ZEROS, name=self._next_name("zeros"),
            attrs={"shape": shape},
            result_type=TensorType(dtype, shape),
        ))

    def full(self, shape: tuple[int, ...], value: float, dtype: ScalarType = ScalarType.FLOAT32) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.FULL, name=self._next_name("full"),
            attrs={"shape": shape, "value": value},
            result_type=TensorType(dtype, shape),
        ))

    def where(self, cond: IRNode, true_val: IRNode, false_val: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.WHERE, name=self._next_name("where"),
            operands=[cond, true_val, false_val],
            result_type=true_val.result_type,
        ))

    def constant(self, value: int | float, dtype: ScalarType = ScalarType.INT32) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.CONSTANT, name=self._next_name("const"),
            attrs={"value": value},
            result_type=dtype,
        ))

    def cast(self, x: IRNode, dtype: ScalarType) -> IRNode:
        if isinstance(x.result_type, TensorType):
            result_type = TensorType(dtype, x.result_type.shape)
        else:
            result_type = dtype
        return self._emit(IRNode(
            op=OpKind.CAST, name=self._next_name("cast"),
            operands=[x], attrs={"dtype": dtype},
            result_type=result_type,
        ))

    def barrier(self) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.BARRIER, name=self._next_name("barrier"),
        ))

    # --- Atomic ---

    def atomic_add(self, ptr: IRNode, offsets: IRNode, value: IRNode) -> IRNode:
        return self._emit(IRNode(
            op=OpKind.ATOMIC_ADD, name=self._next_name("atomic_add"),
            operands=[ptr, offsets, value],
        ))

    # --- Build kernel ---

    def build_kernel(self, name: str, block_size: int = 256) -> KernelIR:
        return KernelIR(
            name=name,
            params=list(self._params),
            body=list(self._nodes),
            block_size=block_size,
        )

    def add_param(self, name: str, param_type, is_constexpr: bool = False) -> KernelParam:
        param = KernelParam(name=name, param_type=param_type, is_constexpr=is_constexpr)
        self._params.append(param)
        return param
