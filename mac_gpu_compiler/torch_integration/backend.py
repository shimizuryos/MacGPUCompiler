"""PyTorch torch.compile backend for Metal.

Registers a custom backend that intercepts torch.compile'd models,
captures the FX graph, and generates optimized Metal kernels for
operations that benefit from GPU compilation.

Usage:
    import torch
    from mac_gpu_compiler.torch_integration import metal_backend

    model = torch.compile(model, backend=metal_backend)
"""

from __future__ import annotations

import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)

_BACKEND_REGISTERED = False


def metal_backend(gm, example_inputs):
    """Custom torch.compile backend targeting Metal.

    This function is called by torch.compile with:
    - gm: an FX GraphModule representing the captured computation graph
    - example_inputs: example tensors for shape/dtype inference

    Returns a compiled function that executes on Metal GPU.
    """
    from mac_gpu_compiler.torch_integration.fx_to_metal import fx_graph_to_metal

    try:
        compiled_fn = fx_graph_to_metal(gm, example_inputs)
        logger.info(f"Successfully compiled graph with {len(gm.graph.nodes)} nodes to Metal")
        return compiled_fn
    except Exception as e:
        logger.warning(f"Metal compilation failed, falling back to eager: {e}")
        return gm.forward


def register_backend():
    """Register the Metal backend with torch.compile."""
    global _BACKEND_REGISTERED
    if _BACKEND_REGISTERED:
        return

    try:
        import torch
        from torch._dynamo import register_backend as dynamo_register

        dynamo_register(metal_backend, "metal")
        _BACKEND_REGISTERED = True
        logger.info("Registered 'metal' backend for torch.compile")
    except ImportError:
        logger.warning("PyTorch not available — torch.compile backend not registered")
    except Exception as e:
        logger.warning(f"Failed to register Metal backend: {e}")


# Auto-register on import
register_backend()
