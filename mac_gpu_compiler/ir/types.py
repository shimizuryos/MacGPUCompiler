"""Type system for the Metal IR."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class ScalarType(Enum):
    """Scalar data types supported by Metal."""

    FLOAT32 = auto()
    FLOAT16 = auto()
    BFLOAT16 = auto()
    INT32 = auto()
    INT16 = auto()
    INT8 = auto()
    UINT32 = auto()
    UINT16 = auto()
    UINT8 = auto()
    BOOL = auto()

    @property
    def metal_name(self) -> str:
        _map = {
            ScalarType.FLOAT32: "float",
            ScalarType.FLOAT16: "half",
            ScalarType.BFLOAT16: "bfloat",
            ScalarType.INT32: "int",
            ScalarType.INT16: "short",
            ScalarType.INT8: "char",
            ScalarType.UINT32: "uint",
            ScalarType.UINT16: "ushort",
            ScalarType.UINT8: "uchar",
            ScalarType.BOOL: "bool",
        }
        return _map[self]

    @property
    def byte_size(self) -> int:
        _map = {
            ScalarType.FLOAT32: 4,
            ScalarType.FLOAT16: 2,
            ScalarType.BFLOAT16: 2,
            ScalarType.INT32: 4,
            ScalarType.INT16: 2,
            ScalarType.INT8: 1,
            ScalarType.UINT32: 4,
            ScalarType.UINT16: 2,
            ScalarType.UINT8: 1,
            ScalarType.BOOL: 1,
        }
        return _map[self]


@dataclass(frozen=True)
class PointerType:
    """Pointer to a buffer of scalar values."""

    element_type: ScalarType
    address_space: str = "device"  # device, threadgroup, constant

    @property
    def metal_name(self) -> str:
        return f"{self.address_space} {self.element_type.metal_name}*"


@dataclass(frozen=True)
class TensorType:
    """Block/tile type — a fixed-size vector of scalars operated on in parallel."""

    element_type: ScalarType
    shape: tuple[int, ...]

    @property
    def numel(self) -> int:
        result = 1
        for s in self.shape:
            result *= s
        return result


@dataclass(frozen=True)
class ConstExprType:
    """Compile-time constant (e.g., block sizes)."""

    value: int | float | bool
