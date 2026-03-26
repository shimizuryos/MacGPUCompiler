"""Example: Softmax kernel with MacGPUCompiler.

Demonstrates a more complex kernel with reductions (max, sum)
and multiple math operations (exp, div).

The softmax operation: softmax(x)_i = exp(x_i - max(x)) / sum(exp(x - max(x)))

This kernel fuses the entire softmax into a single GPU dispatch,
avoiding the overhead of multiple kernel launches.
"""

from mac_gpu_compiler import metal_kernel, mt

BLOCK_SIZE = 256


@metal_kernel
def softmax(x_ptr, out_ptr, n: mt.constexpr):
    pid = mt.program_id(0)
    offsets = pid * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    mask = offsets < n

    # Load input
    x = mt.load(x_ptr + offsets, mask=mask)

    # Numerical stability: subtract max
    x_max = mt.max(x)
    x_shifted = x - x_max

    # Compute exp and normalize
    x_exp = mt.exp(x_shifted)
    x_sum = mt.sum(x_exp)
    result = x_exp / x_sum

    # Store output
    mt.store(out_ptr + offsets, result, mask=mask)


@metal_kernel
def fused_softmax_cross_entropy(logits_ptr, labels_ptr, loss_ptr, n: mt.constexpr):
    """Fused softmax + cross-entropy loss in a single kernel."""
    pid = mt.program_id(0)
    offsets = pid * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    mask = offsets < n

    logits = mt.load(logits_ptr + offsets, mask=mask)
    labels = mt.load(labels_ptr + offsets, mask=mask)

    # Softmax
    logits_max = mt.max(logits)
    logits_shifted = logits - logits_max
    exp_logits = mt.exp(logits_shifted)
    sum_exp = mt.sum(exp_logits)
    log_softmax = logits_shifted - mt.log(sum_exp)

    # Cross-entropy: -sum(labels * log_softmax)
    loss = -(labels * log_softmax)
    total_loss = mt.sum(loss)

    mt.store(loss_ptr + offsets, loss, mask=mask)


if __name__ == "__main__":
    print("=" * 60)
    print("MacGPUCompiler — Softmax Example")
    print("=" * 60)

    msl = softmax.compile({"n": 1024})
    print("\n--- Generated Metal Shading Language ---")
    print(msl)

    print("\n--- Fused Softmax + Cross-Entropy ---")
    msl2 = fused_softmax_cross_entropy.compile({"n": 1024})
    print(msl2)
