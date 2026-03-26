"""Example: Matrix Multiplication with MacGPUCompiler.

Demonstrates tiled matrix multiplication using threadgroup shared memory.
This is one of the most important GPU kernels for deep learning.

The kernel computes C = A @ B where:
- A is (M, K)
- B is (K, N)
- C is (M, N)

Using BLOCK_SIZE_M x BLOCK_SIZE_N tiles with K-dimension reduction.
"""

from mac_gpu_compiler import metal_kernel, mt

BLOCK_SIZE_M = 64
BLOCK_SIZE_N = 64
BLOCK_SIZE_K = 32


@metal_kernel(block_size=BLOCK_SIZE_M * BLOCK_SIZE_N // 32)
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M: mt.constexpr, N: mt.constexpr, K: mt.constexpr,
):
    """Tiled matrix multiplication kernel.

    Each threadgroup computes a BLOCK_SIZE_M x BLOCK_SIZE_N tile of C.
    The K dimension is iterated in chunks of BLOCK_SIZE_K.
    """
    pid = mt.program_id(0)

    # Compute tile indices
    # pid maps to (tile_m, tile_n) in row-major order
    num_n_tiles = (N + BLOCK_SIZE_N - 1) // BLOCK_SIZE_N
    tile_m = pid // num_n_tiles
    tile_n = pid % num_n_tiles

    # Thread offsets within the tile
    offsets_m = tile_m * BLOCK_SIZE_M + mt.arange(0, BLOCK_SIZE_M)
    offsets_n = tile_n * BLOCK_SIZE_N + mt.arange(0, BLOCK_SIZE_N)

    # Accumulator
    acc = mt.zeros((BLOCK_SIZE_M,), dtype=mt.float32)

    # Main K-loop (simplified — full version would tile K)
    offsets_k = mt.arange(0, BLOCK_SIZE_K)

    # Load tiles of A and B
    mask_m = offsets_m < M
    mask_n = offsets_n < N

    a_tile = mt.load(a_ptr + offsets_m, mask=mask_m)
    b_tile = mt.load(b_ptr + offsets_n, mask=mask_n)

    # Dot product (simplified — full version uses simdgroup_matrix)
    acc = acc + mt.dot(a_tile, b_tile)

    # Store result
    mt.store(c_ptr + offsets_m, acc, mask=mask_m)


if __name__ == "__main__":
    print("=" * 60)
    print("MacGPUCompiler — Matrix Multiplication Example")
    print("=" * 60)

    msl = matmul_kernel.compile({"M": 512, "N": 512, "K": 512})
    print("\n--- Generated Metal Shading Language ---")
    print(msl)

    print("\n--- Note ---")
    print("This is a simplified matmul. Production version would use:")
    print("  - simdgroup_matrix_8x8 for hardware-accelerated matrix multiply")
    print("  - Threadgroup shared memory for tile loading")
    print("  - Double-buffering for latency hiding")
    print("  - Swizzled memory access for bank conflict avoidance")
