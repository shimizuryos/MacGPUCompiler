"""Example: Vector Addition with MacGPUCompiler.

This is the "Hello World" of GPU computing — adding two vectors element-wise.
Demonstrates the basic workflow: define kernel → compile → inspect MSL output.

Equivalent Triton code:
    @triton.jit
    def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        output = x + y
        tl.store(output_ptr + offsets, output, mask=mask)
"""

from mac_gpu_compiler import metal_kernel, mt

BLOCK_SIZE = 256


@metal_kernel
def vector_add(x_ptr, y_ptr, out_ptr, n: mt.constexpr):
    # Get the program (threadgroup) ID
    pid = mt.program_id(0)

    # Compute offsets for this block
    offsets = pid * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)

    # Create a mask for out-of-bounds elements
    mask = offsets < n

    # Load inputs
    x = mt.load(x_ptr + offsets, mask=mask)
    y = mt.load(y_ptr + offsets, mask=mask)

    # Compute and store result
    mt.store(out_ptr + offsets, x + y, mask=mask)


if __name__ == "__main__":
    # Compile and print the generated Metal Shading Language
    print("=" * 60)
    print("MacGPUCompiler — Vector Addition Example")
    print("=" * 60)

    # Trace to IR
    ir = vector_add.trace({"n": 1024})
    print("\n--- IR ---")
    print(ir)

    # Compile to Metal Shading Language
    msl = vector_add.compile({"n": 1024})
    print("\n--- Generated Metal Shading Language ---")
    print(msl)

    # Show how to launch (on macOS with Metal)
    print("\n--- Launch Example (requires macOS + Metal) ---")
    print("""
    import numpy as np
    n = 1024
    x = np.random.randn(n).astype(np.float32)
    y = np.random.randn(n).astype(np.float32)
    out = np.zeros(n, dtype=np.float32)

    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    vector_add[grid](x, y, out, n)
    """)
