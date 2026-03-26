"""MacGPUCompiler — A Python GPU compiler targeting Apple Metal.

Provides a Triton-like DSL for writing GPU kernels in Python that compile
to Metal Shading Language and execute on Apple Silicon GPUs.

Example:
    @metal_kernel
    def vector_add(x_ptr, y_ptr, out_ptr, n: mt.constexpr):
        pid = mt.program_id(0)
        offsets = pid * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
        mask = offsets < n
        x = mt.load(x_ptr + offsets, mask=mask)
        y = mt.load(y_ptr + offsets, mask=mask)
        mt.store(out_ptr + offsets, x + y, mask=mask)
"""

__version__ = "0.1.0"

from mac_gpu_compiler.frontend.decorator import metal_kernel
from mac_gpu_compiler.frontend.language import mt
from mac_gpu_compiler.runtime.metal_runtime import MetalRuntime

__all__ = ["metal_kernel", "mt", "MetalRuntime", "__version__"]
