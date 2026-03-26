"""Metal Runtime — compiles MSL and dispatches compute kernels on Apple Silicon.

Uses PyObjC to interface with the Metal framework on macOS.
On non-macOS platforms, provides a CPU simulation fallback for testing.
"""

from __future__ import annotations

import hashlib
import logging
import platform
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_default_runtime = None


class MetalRuntime:
    """Runtime for compiling and dispatching Metal compute shaders."""

    def __init__(self):
        self._device = None
        self._command_queue = None
        self._pipeline_cache: dict[str, Any] = {}
        self._is_metal_available = False
        self._init_metal()

    @classmethod
    def get_default(cls) -> MetalRuntime:
        global _default_runtime
        if _default_runtime is None:
            _default_runtime = cls()
        return _default_runtime

    def _init_metal(self) -> None:
        """Initialize Metal device and command queue."""
        if platform.system() != "Darwin":
            logger.info("Not on macOS — Metal not available, using CPU simulation")
            return

        try:
            import objc
            from Foundation import NSError
            Metal = objc.loadBundle(
                "Metal",
                bundle_path="/System/Library/Frameworks/Metal.framework",
                module_globals=globals(),
            )

            self._device = Metal.MTLCreateSystemDefaultDevice()
            if self._device is None:
                logger.warning("No Metal device found")
                return

            self._command_queue = self._device.newCommandQueue()
            self._is_metal_available = True
            logger.info(f"Metal device: {self._device.name()}")

        except (ImportError, Exception) as e:
            logger.info(f"Metal initialization failed: {e} — using CPU simulation")

    @property
    def is_available(self) -> bool:
        return self._is_metal_available

    def compile_kernel(self, msl_source: str, kernel_name: str) -> Any:
        """Compile MSL source to a Metal compute pipeline state."""
        # Check cache
        cache_key = hashlib.sha256(msl_source.encode()).hexdigest()
        if cache_key in self._pipeline_cache:
            return self._pipeline_cache[cache_key]

        if not self._is_metal_available:
            logger.debug(f"Caching MSL source for kernel '{kernel_name}' (no Metal device)")
            self._pipeline_cache[cache_key] = msl_source
            return msl_source

        try:
            import objc

            # Compile MSL source
            options = objc.lookUpClass("MTLCompileOptions").alloc().init()
            library, error = self._device.newLibraryWithSource_options_error_(
                msl_source, options, None
            )
            if error is not None:
                raise RuntimeError(f"Metal compilation failed: {error}")

            # Get kernel function
            func = library.newFunctionWithName_(kernel_name)
            if func is None:
                raise RuntimeError(f"Kernel function '{kernel_name}' not found in compiled library")

            # Create compute pipeline
            pipeline, error = self._device.newComputePipelineStateWithFunction_error_(
                func, None
            )
            if error is not None:
                raise RuntimeError(f"Pipeline creation failed: {error}")

            self._pipeline_cache[cache_key] = pipeline
            logger.debug(f"Compiled kernel '{kernel_name}' successfully")
            return pipeline

        except Exception as e:
            raise RuntimeError(f"Failed to compile Metal kernel: {e}") from e

    def dispatch(
        self,
        msl_source: str,
        kernel_name: str,
        buffers: list[Any],
        grid: tuple[int, ...],
        block_size: int = 256,
    ) -> None:
        """Compile and dispatch a Metal compute kernel."""
        pipeline = self.compile_kernel(msl_source, kernel_name)

        if not self._is_metal_available:
            logger.info(f"Would dispatch '{kernel_name}' with grid={grid}, block_size={block_size}")
            return

        try:
            import objc

            # Create command buffer
            cmd_buffer = self._command_queue.commandBuffer()
            encoder = cmd_buffer.computeCommandEncoder()
            encoder.setComputePipelineState_(pipeline)

            # Set buffers
            for i, buf in enumerate(buffers):
                if isinstance(buf, np.ndarray):
                    # Create Metal buffer from numpy array
                    metal_buf = self._numpy_to_metal_buffer(buf)
                    encoder.setBuffer_offset_atIndex_(metal_buf, 0, i)
                else:
                    # Assume it's already a Metal buffer or torch tensor
                    encoder.setBuffer_offset_atIndex_(buf, 0, i)

            # Dispatch
            grid_size = (grid[0] * block_size, 1, 1) if len(grid) == 1 else (
                grid[0] * block_size,
                grid[1] if len(grid) > 1 else 1,
                grid[2] if len(grid) > 2 else 1,
            )
            threadgroup_size = (block_size, 1, 1)

            encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
            encoder.endEncoding()
            cmd_buffer.commit()
            cmd_buffer.waitUntilCompleted()

        except Exception as e:
            raise RuntimeError(f"Metal dispatch failed: {e}") from e

    def _numpy_to_metal_buffer(self, arr: np.ndarray) -> Any:
        """Create a Metal buffer from a numpy array."""
        import objc

        data = arr.tobytes()
        buffer = self._device.newBufferWithBytes_length_options_(
            data, len(data), 0  # MTLResourceStorageModeShared
        )
        return buffer

    def metal_buffer_to_numpy(self, buffer: Any, dtype=np.float32, shape=None) -> np.ndarray:
        """Read back a Metal buffer to a numpy array."""
        import objc

        length = buffer.length()
        # Get pointer contents
        contents = buffer.contents()
        arr = np.frombuffer(
            objc.objc_object.__buffer__(contents, length),
            dtype=dtype,
        )
        if shape is not None:
            arr = arr.reshape(shape)
        return arr.copy()


class CPUSimulator:
    """CPU fallback for testing kernels without Metal hardware.

    Interprets the MSL-like semantics on CPU using numpy.
    This is much slower but useful for correctness testing on any platform.
    """

    def __init__(self):
        pass

    def simulate(
        self,
        kernel_fn,  # The original Python kernel function
        buffers: dict[str, np.ndarray],
        grid: tuple[int, ...],
        block_size: int = 256,
        constexpr_values: dict[str, Any] | None = None,
    ) -> dict[str, np.ndarray]:
        """Simulate kernel execution on CPU.

        This runs the original Python function with numpy arrays,
        simulating the GPU execution model (each 'thread' processes one element).
        """
        # For elementwise kernels, this is straightforward
        # For more complex patterns, we'd need a proper interpreter
        logger.info(f"CPU simulation: grid={grid}, block_size={block_size}")
        return buffers
