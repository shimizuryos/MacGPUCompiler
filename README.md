# MacGPUCompiler

A Python GPU compiler targeting Apple Metal — Triton-like DSL for Apple Silicon.

## Why?

[OpenAI Triton](https://github.com/triton-lang/triton) enables `torch.compile` to generate optimized GPU kernels, but only supports NVIDIA CUDA. This means macOS users cannot benefit from `torch.compile`, resulting in **4-5x slower inference** on Apple Silicon compared to equivalent NVIDIA hardware.

MacGPUCompiler fills this gap by providing:
- A **Triton-compatible Python DSL** (`mt.*` API mirrors `tl.*`)
- An **IR → Metal Shading Language compiler** with optimization passes
- A **Metal runtime** for JIT compilation and GPU dispatch
- A **`torch.compile` backend** (WIP) for drop-in PyTorch acceleration

## Quick Start

```bash
pip install -e .
```

```python
from mac_gpu_compiler import metal_kernel, mt

BLOCK_SIZE = 256

@metal_kernel
def vector_add(x_ptr, y_ptr, out_ptr, n: mt.constexpr):
    pid = mt.program_id(0)
    offsets = pid * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = mt.load(x_ptr + offsets, mask=mask)
    y = mt.load(y_ptr + offsets, mask=mask)
    mt.store(out_ptr + offsets, x + y, mask=mask)

# Compile to Metal Shading Language
msl = vector_add.compile({"n": 1024})
print(msl)

# Launch on GPU (macOS only)
import numpy as np
n = 1024
grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
vector_add[grid](np.zeros(n, dtype=np.float32),
                 np.ones(n, dtype=np.float32),
                 np.zeros(n, dtype=np.float32), n)
```

## Architecture

```
Python kernel (@metal_kernel)
    ↓ Tracing (frontend/tracer.py)
Internal IR (ir/nodes.py)
    ↓ Optimization (optimizer/passes.py)
    │  • Dead code elimination
    │  • Constant folding
    │  • Elementwise fusion
    │  • Vectorized memory access
Optimized IR
    ↓ Code generation (codegen/metal_codegen.py)
Metal Shading Language (MSL)
    ↓ Metal API (runtime/metal_runtime.py)
GPU Execution on Apple Silicon
```

## API Reference

### Kernel Language (`mt`)

| Function | Description |
|---|---|
| `mt.program_id(axis)` | Threadgroup position in grid |
| `mt.arange(start, end)` | Thread-distributed range |
| `mt.load(ptr, mask=, other=)` | Masked memory load |
| `mt.store(ptr, value, mask=)` | Masked memory store |
| `mt.dot(a, b)` | Matrix multiplication |
| `mt.exp/log/sqrt/tanh/...` | Element-wise math |
| `mt.sum/max/min(x, axis=)` | Reductions |
| `mt.where(cond, a, b)` | Conditional select |
| `mt.zeros/full(shape, dtype=)` | Block initialization |
| `mt.atomic_add(ptr, value)` | Atomic operations |
| `mt.constexpr` | Compile-time constant annotation |

### torch.compile Backend (WIP)

```python
import torch
from mac_gpu_compiler.torch_integration import metal_backend

model = torch.compile(model, backend="metal")
```

## Examples

```bash
python examples/vector_add.py   # Basic vector addition
python examples/softmax.py      # Fused softmax kernel
python examples/matmul.py       # Tiled matrix multiplication
```

## Development

```bash
pip install -e ".[dev]"
pytest tests/
```

## Roadmap

- [x] Python DSL (Triton-compatible `mt.*` API)
- [x] IR system with SSA naming
- [x] Metal Shading Language code generator
- [x] Optimization passes (DCE, constant folding, vectorization)
- [x] Metal runtime (PyObjC-based)
- [x] Basic torch.compile backend skeleton
- [ ] simdgroup_matrix support for hardware-accelerated matmul
- [ ] Threadgroup shared memory promotion
- [ ] Auto-tuning (block size, tiling)
- [ ] float16/bfloat16 support
- [ ] Full torch.compile integration (FX graph → fused Metal kernels)
- [ ] Benchmark suite vs MPS eager mode

## License

MIT
