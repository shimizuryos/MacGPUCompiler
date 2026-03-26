"""The @metal_kernel decorator — entry point for kernel compilation."""

from __future__ import annotations

import inspect
from functools import wraps
from typing import Any

from mac_gpu_compiler.frontend.language import constexpr


class MetalKernel:
    """A compiled Metal GPU kernel.

    Created by the @metal_kernel decorator. Lazily compiles the kernel
    on first invocation with concrete grid/block parameters.
    """

    def __init__(self, fn, num_warps: int = 4, block_size: int = 256):
        self._fn = fn
        self._num_warps = num_warps
        self._block_size = block_size
        self._sig = inspect.signature(fn)
        self._param_names = list(self._sig.parameters.keys())
        self._constexpr_params = self._find_constexpr_params()
        self._compiled_cache: dict[tuple, Any] = {}
        # Preserve function metadata
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__
        self.__module__ = fn.__module__

    def _find_constexpr_params(self) -> set[str]:
        """Find parameters annotated with mt.constexpr."""
        result = set()
        for name, param in self._sig.parameters.items():
            ann = param.annotation
            if ann is constexpr or (isinstance(ann, type) and issubclass(ann, constexpr)):
                result.add(name)
        return result

    def __getitem__(self, grid):
        """Kernel launch syntax: kernel[grid](args...)"""
        if isinstance(grid, int):
            grid = (grid,)
        elif callable(grid):
            # grid can be a lambda that takes meta dict
            grid = grid
        return _KernelLauncher(self, grid)

    def trace(self, constexpr_values: dict[str, Any] | None = None) -> Any:
        """Trace the kernel to produce IR (for debugging/inspection)."""
        from mac_gpu_compiler.frontend.tracer import KernelTracer

        tracer = KernelTracer(block_size=self._block_size)
        return tracer.trace(self._fn, self._param_names, constexpr_values or {})

    def compile(self, constexpr_values: dict[str, Any] | None = None) -> str:
        """Compile the kernel to Metal Shading Language source code."""
        from mac_gpu_compiler.codegen.metal_codegen import MetalCodegen

        ir = self.trace(constexpr_values)

        from mac_gpu_compiler.optimizer.passes import optimize
        ir = optimize(ir)

        codegen = MetalCodegen()
        return codegen.generate(ir)


class _KernelLauncher:
    """Handles kernel[grid](args...) invocation."""

    def __init__(self, kernel: MetalKernel, grid):
        self._kernel = kernel
        self._grid = grid

    def __call__(self, *args, **kwargs):
        """Launch the kernel with the given arguments."""
        # Resolve grid if it's a callable
        grid = self._grid
        if callable(grid):
            meta = {}
            for name, val in zip(self._kernel._param_names, args):
                if name in self._kernel._constexpr_params:
                    meta[name] = val
            meta.update(kwargs)
            grid = grid(meta)
            if isinstance(grid, int):
                grid = (grid,)

        # Separate constexpr values from buffer pointers
        constexpr_values = {}
        buffer_args = []
        for name, val in zip(self._kernel._param_names, args):
            if name in self._kernel._constexpr_params:
                constexpr_values[name] = val
            else:
                buffer_args.append(val)

        # Check compilation cache
        cache_key = tuple(sorted(constexpr_values.items()))
        if cache_key not in self._kernel._compiled_cache:
            msl_source = self._kernel.compile(constexpr_values)
            self._kernel._compiled_cache[cache_key] = msl_source

        msl_source = self._kernel._compiled_cache[cache_key]

        # Try to dispatch via Metal runtime
        try:
            from mac_gpu_compiler.runtime.metal_runtime import MetalRuntime
            runtime = MetalRuntime.get_default()
            runtime.dispatch(
                msl_source=msl_source,
                kernel_name=self._kernel.__name__,
                buffers=buffer_args,
                grid=grid,
                block_size=self._kernel._block_size,
            )
        except ImportError:
            # If we can't dispatch (e.g., not on macOS), just return the MSL
            return msl_source


def metal_kernel(fn=None, *, num_warps: int = 4, block_size: int = 256):
    """Decorator to define a Metal GPU kernel.

    Usage:
        @metal_kernel
        def vector_add(x_ptr, y_ptr, out_ptr, n: mt.constexpr):
            ...

        # With options:
        @metal_kernel(num_warps=8, block_size=512)
        def matmul(a_ptr, b_ptr, c_ptr, ...):
            ...
    """
    if fn is not None:
        # @metal_kernel without arguments
        return MetalKernel(fn)

    # @metal_kernel(...) with arguments
    def decorator(fn):
        return MetalKernel(fn, num_warps=num_warps, block_size=block_size)
    return decorator
